"""The batch session's state: the file queue a run pulls from.

The queue is plain Python guarded by one lock, shared between the thread that
owns the display and the worker thread that pulls files — which is why every
compound operation here takes the lock once rather than leaving the caller to
compose reads. A status is one of the codes below — the engine's own tokens,
never text for a reader; the words a user sees are composed in the ui layer.
A path with no entry counts as queued, because a path is runnable from the
moment it is added, before anything has recorded a status for it.
"""

import logging
import threading
import time
from typing import Callable, Dict, List, Optional

logger = logging.getLogger("HebrewScribe")

# The status a file can hold in the queue. Scheduling turns on QUEUED, and
# the ui layer maps each of these to the word it shows.
QUEUED = "queued"
RUNNING = "running"
DONE = "done"
FAILED = "failed"
CANCELLED = "cancelled"

STATUS_CODES = (QUEUED, RUNNING, DONE, FAILED, CANCELLED)


class FileQueue:
    """The ordered file list, its statuses, and the run's claims.

    ``paths``, ``status``, ``claimed`` and ``run_started`` are exposed
    directly and ``lock`` guards them; a consumer composing its own compound
    operation takes the lock itself. The methods below are the operations
    the engine needs to be atomic.
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.paths: List[str] = []
        # path -> status code. Maintained by whoever renders the queue;
        # read by the worker under the lock instead of any widget, so a
        # worker-thread read can neither hit a mid-rebuild display nor
        # deadlock against a display thread waiting on the same lock.
        self.status: Dict[str, str] = {}
        # Paths handed to the worker but whose status does not say so yet.
        # The worker adds and drops entries; the claim is what stops one
        # file being handed out twice while its status still reads QUEUED.
        self.claimed: set = set()
        # Paths this run has begun. The run's denominator is these plus what
        # is still queued — a set, because a file retried after model
        # recovery starts twice and must count once.
        self.run_started: set = set()

    # -- queue membership ---------------------------------------------------

    def add(self, path: str) -> None:
        """Append *path* as queued. The caller de-duplicates and normalises;
        this method records."""
        with self.lock:
            self.paths.append(path)
            self.status[path] = QUEUED

    def remove(self, paths) -> None:
        """Drop *paths* from the queue and forget their state.

        Claims are deliberately not consulted here: which rows may be removed
        while a run is going is the caller's ruling to make, before calling.
        """
        gone = set(paths)
        with self.lock:
            self.paths[:] = [p for p in self.paths if p not in gone]
            for p in gone:
                self.status.pop(p, None)
                self.claimed.discard(p)

    def clear(self) -> None:
        with self.lock:
            self.paths.clear()
            self.status.clear()
            self.claimed.clear()

    def reorder(self, new_order: List[str]) -> None:
        """Replace the ordering with *new_order*, a permutation of ``paths``."""
        with self.lock:
            if sorted(new_order) != sorted(self.paths):
                raise ValueError("reorder must be handed a permutation of "
                                 "the queued paths")
            self.paths[:] = list(new_order)

    def reorder_queued(self, new_order: List[str]) -> bool:
        """Adopt *new_order* if it leaves every file the run holds in place.

        Reordering is allowed while a run is going, for the files it has not
        reached. Which files those are is decided here, under the lock,
        rather than by whoever composed the order: a file the worker took
        while that was being decided still reads queued until the display
        catches up, so the claim is consulted as well as the status.

        Returns whether the order was adopted; a caller that is refused
        should redraw from ``paths``, which is what actually holds.
        """
        with self.lock:
            if sorted(new_order) != sorted(self.paths):
                raise ValueError("reorder must be handed a permutation of "
                                 "the queued paths")
            for index, path in enumerate(self.paths):
                held = (self.status.get(path, QUEUED) != QUEUED
                        or path in self.claimed)
                if held and new_order[index] != path:
                    return False
            self.paths[:] = list(new_order)
            return True

    # -- status -------------------------------------------------------------

    def set_status(self, path: str, status: str) -> None:
        with self.lock:
            self.status[path] = status

    # -- the worker's pull surface ------------------------------------------

    def next_file(self) -> Optional[str]:
        """Claim the next queued file and return it, or None if none remain.

        Called on the worker thread. The claim is what stops one file being
        handed out twice: a status does not read RUNNING until the display
        has caught up, and a file that fails in well under one display poll
        is asked for again before that happens — so the answer is recorded
        here, at the moment the file is given out.
        """
        with self.lock:
            for path in self.paths:
                if (self.status.get(path, QUEUED) == QUEUED
                        and path not in self.claimed):
                    self.claimed.add(path)
                    # Handing a file out is what starting it means, so the
                    # run's own numerator is recorded here rather than left
                    # to whoever is displaying the run. Both hosts then read
                    # the same count without either keeping it.
                    self.run_started.add(path)
                    return path
            return None

    def release_claim(self, path: Optional[str]) -> None:
        """Forget a claim once the path's own status carries the outcome."""
        if not path:
            return
        with self.lock:
            self.claimed.discard(path)

    def claimed_snapshot(self) -> set:
        """A copy of the claims, safe to read outside the lock."""
        with self.lock:
            return set(self.claimed)

    def mark_started(self, path: str) -> None:
        with self.lock:
            self.run_started.add(path)

    def run_files(self) -> List[str]:
        """The paths this run covers, in queue order.

        What it has started plus what is still queued — the same rule
        :meth:`run_total` counts by, for a consumer that needs the files
        themselves rather than how many there are.
        """
        with self.lock:
            return [p for p in self.paths
                    if p in self.run_started
                    or self.status.get(p, QUEUED) == QUEUED]

    def run_total(self) -> int:
        """How many files this run will process, as things stand.

        Files can be added or removed while a run is going, so the figure is
        computed on demand rather than held from the start. Counted per run:
        finished and failed rows from earlier runs stay listed and are not
        part of this one. Never less than 1 — every caller divides by it or
        renders "n of N".

        A file this run has begun is counted once, by ``run_started``: it
        still reads queued between being handed out and the display catching
        up, and counting it on both sides made the total jump by one for as
        long as that lasted.
        """
        with self.lock:
            queued = sum(1 for p in self.paths
                         if p not in self.run_started
                         and self.status.get(p, QUEUED) == QUEUED)
            started = len(self.run_started)
        return max(1, started + queued)

    def run_index(self) -> int:
        """Which file of the run is in hand, counting from 1.

        The numerator to :meth:`run_total`'s denominator, and read the same
        way: from the queue, on demand, so a file added while the run is
        going cannot leave it quoting a number fixed at the start. Files are
        taken one at a time, so how many have begun is which one that is. A
        file retried after model recovery begins twice and counts once,
        because ``run_started`` is a set.
        """
        with self.lock:
            return len(self.run_started)

    def reset_run(self) -> None:
        """Forget the previous run's claims and starts, at run start."""
        with self.lock:
            self.claimed.clear()
            self.run_started.clear()


class TranscriptionSession:
    """One batch run: the worker thread, the control flags, the pause clock.

    Implements the QueueHost protocol by composing a :class:`FileQueue` and
    forwarding every worker event to *on_event* — a callable the consumer
    supplies, typically one that enqueues for its own thread to drain.

    The pause clock is canonical here. ``paused`` / ``resumed`` pass through
    :meth:`post_event` on their way out, so the accounting is updated by the
    thread that knows, in the order it knew it; consumers read
    :meth:`paused_now` and :meth:`elapsed` instead of keeping a second clock.
    """

    def __init__(self, queue: FileQueue,
                 on_event: Callable[[str, dict], None]) -> None:
        self.queue = queue
        self._on_event = on_event
        self.pause_event = threading.Event()
        self.pause_event.set()
        self.cancel_requested = False
        self.stop_requested = False
        self.thread: Optional[threading.Thread] = None
        self._clock_lock = threading.Lock()
        self._paused_total = 0.0
        self._pause_started_at: Optional[float] = None

    # -- QueueHost --------------------------------------------------------

    def post_event(self, kind: str, **payload) -> None:
        if kind == "paused":
            with self._clock_lock:
                if self._pause_started_at is None:
                    self._pause_started_at = time.time()
        elif kind == "resumed":
            with self._clock_lock:
                if self._pause_started_at is not None:
                    self._paused_total += time.time() - self._pause_started_at
                    self._pause_started_at = None
        self._on_event(kind, payload)

    def next_file(self) -> Optional[str]:
        return self.queue.next_file()

    # -- lifecycle --------------------------------------------------------

    def is_running(self) -> bool:
        return bool(self.thread and self.thread.is_alive())

    def start(self, opts) -> None:
        """Reset the run state and start the worker on a daemon thread.

        The thread is guarded: a crash in the worker is an event
        (``fatal_error``), never a silent dead run — a consumer that locked
        its controls at start needs something to release them.
        """
        if self.is_running():
            raise RuntimeError("a transcription run is already going")
        # Imported here rather than at module top so that importing the
        # session (for the queue alone) stays independent of the worker.
        from hebrewscribe.core.worker import run_transcription_worker
        self.cancel_requested = False
        self.stop_requested = False
        self.pause_event.set()
        with self._clock_lock:
            self._paused_total = 0.0
            self._pause_started_at = None
        self.queue.reset_run()

        def _guarded_worker():
            try:
                run_transcription_worker(self, opts)
            except Exception:
                logger.error("Worker thread crashed unexpectedly",
                             exc_info=True)
                self.post_event(
                    "fatal_error",
                    message="Unexpected internal error. "
                            "The details are in the log file.")

        self.thread = threading.Thread(target=_guarded_worker, daemon=True)
        self.thread.start()

    def pause(self) -> None:
        self.pause_event.clear()

    def resume(self) -> None:
        self.pause_event.set()

    def cancel(self) -> None:
        """Stop at the next safe point, abandoning the current file.

        Releases the pause as well: a paused worker is parked in
        wait_if_paused and would never reach the cancel check.
        """
        self.cancel_requested = True
        self.pause_event.set()

    def stop_after_current(self) -> None:
        """Finish the file in hand, then end the run. Releases the pause for
        the same reason cancel does."""
        self.stop_requested = True
        self.pause_event.set()

    # -- the pause clock --------------------------------------------------

    def paused_now(self) -> float:
        """Total seconds this run has spent paused, including a pause in
        progress."""
        with self._clock_lock:
            total = self._paused_total
            if self._pause_started_at is not None:
                total += time.time() - self._pause_started_at
            return total

    def elapsed(self, started_at: float, paused_at_start: float = 0.0) -> float:
        """Seconds of real work since *started_at*, excluding paused time.

        *paused_at_start* is what :meth:`paused_now` read when the caller's
        clock started, so only pauses inside the interval are subtracted.
        """
        if not started_at:
            return 0.0
        return max(0.0, time.time() - started_at
                   - (self.paused_now() - paused_at_start))
