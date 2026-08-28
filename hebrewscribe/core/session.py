"""The batch session's state: the file queue a run pulls from.

The queue is plain Python guarded by one lock, shared between the thread that
owns the display and the worker thread that pulls files — which is why every
compound operation here takes the lock once rather than leaving the caller to
compose reads. Status values are the display's own strings ("Queued",
"Running", "Done", "Failed", "Cancelled"); the queue stores them verbatim and
treats a path with no entry as "Queued", because a path is runnable from the
moment it is added, before any display has recorded a status for it.
"""

import logging
import threading
import time
from typing import Callable, Dict, List, Optional

logger = logging.getLogger("HebrewScribe")

QUEUED = "Queued"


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
        # path -> display status. Maintained by whoever renders the queue;
        # read by the worker under the lock instead of any widget, so a
        # worker-thread read can neither hit a mid-rebuild display nor
        # deadlock against a display thread waiting on the same lock.
        self.status: Dict[str, str] = {}
        # Paths handed to the worker but whose status does not say so yet.
        # The worker adds and drops entries; the claim is what stops one
        # file being handed out twice while its status still reads Queued.
        self.claimed: set = set()
        # Paths this run has begun. The run's denominator is these plus what
        # is still queued — a set, because a file retried after model
        # recovery starts twice and must count once.
        self.run_started: set = set()

    # -- queue membership ---------------------------------------------------

    def add(self, path: str) -> None:
        """Append *path* as Queued. The caller de-duplicates and normalises;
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

    # -- status -------------------------------------------------------------

    def set_status(self, path: str, status: str) -> None:
        with self.lock:
            self.status[path] = status

    def replace_statuses(self, statuses: Dict[str, str]) -> None:
        """Adopt *statuses* wholesale — for a display that has just rebuilt
        itself and re-derived every row's status."""
        with self.lock:
            self.status.clear()
            self.status.update(statuses)

    def counts_by_status(self) -> Dict[str, int]:
        """How many queued paths carry each status, missing entries Queued."""
        counts: Dict[str, int] = {}
        with self.lock:
            for path in self.paths:
                s = self.status.get(path, QUEUED)
                counts[s] = counts.get(s, 0) + 1
        return counts

    def requeue(self, statuses, *, forget_claims: bool = False) -> List[str]:
        """Reset every path whose status is in *statuses* to Queued.

        Returns the paths changed, in queue order, so a display can repaint
        exactly those rows.
        """
        wanted = set(statuses)
        changed = []
        with self.lock:
            for path in self.paths:
                if self.status.get(path) in wanted:
                    self.status[path] = QUEUED
                    if forget_claims:
                        self.claimed.discard(path)
                    changed.append(path)
        return changed

    def snapshot(self) -> Dict[str, str]:
        """The queue as (path -> status), in order, missing entries Queued."""
        with self.lock:
            return {p: self.status.get(p, QUEUED) for p in self.paths}

    # -- the worker's pull surface ------------------------------------------

    def next_file(self) -> Optional[str]:
        """Claim the next Queued file and return it, or None if none remain.

        Called on the worker thread. The claim is what stops one file being
        handed out twice: a status does not read "Running" until the display
        has caught up, and a file that fails in well under one display poll
        is asked for again before that happens — so the answer is recorded
        here, at the moment the file is given out.
        """
        with self.lock:
            for path in self.paths:
                if (self.status.get(path, QUEUED) == QUEUED
                        and path not in self.claimed):
                    self.claimed.add(path)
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

    def run_total(self) -> int:
        """How many files this run will process, as things stand.

        Read on the worker thread. Files can be removed while a run is going,
        so the figure is computed on demand rather than held from the start.
        Counted per run: Done and Failed rows from earlier runs stay listed
        and are not part of this one. Never less than 1 — every caller
        divides by it or renders "n of N".
        """
        with self.lock:
            queued = sum(1 for p in self.paths
                         if self.status.get(p, QUEUED) == QUEUED)
            started = len(self.run_started)
        return max(1, started + queued)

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

    def run_total(self) -> int:
        return self.queue.run_total()

    # -- lifecycle --------------------------------------------------------

    def is_running(self) -> bool:
        return bool(self.thread and self.thread.is_alive())

    def start(self, opts, total: int) -> None:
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
                run_transcription_worker(self, opts, total)
            except Exception:
                logger.error("Worker thread crashed unexpectedly",
                             exc_info=True)
                self.post_event(
                    "fatal_error",
                    message="Unexpected internal error. "
                            "Check the raw log for details.")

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
