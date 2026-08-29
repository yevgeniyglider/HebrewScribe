"""The host protocols: what the engine needs from whoever runs it.

Two tiers. :class:`ProgressHost` is the minimal surface — events, the
cancel/stop flags and the pause gate — and is all that single-file work such
as the self-test or a diarization pass requires. :class:`QueueHost` adds the
batch queue: the worker pulls files one at a time and asks for the current
total, so the queue can shrink under a running batch.

The cancel and pause helpers live beside the protocols because their contract
is part of the host contract: ``wait_if_paused`` posts the ``paused`` /
``resumed`` pair the GUI's elapsed clock depends on.
"""

import threading
import time
from typing import Optional, Protocol, runtime_checkable


class CancelledByUser(Exception):
    pass


@runtime_checkable
class ProgressHost(Protocol):
    """The minimal host surface: events, flags, and the pause gate."""

    cancel_requested: bool
    stop_requested: bool
    pause_event: threading.Event

    def post_event(self, kind: str, **payload) -> None: ...


@runtime_checkable
class QueueHost(ProgressHost, Protocol):
    """A host that also owns a file queue the worker pulls from."""

    def next_file(self) -> Optional[str]: ...
    # The queue can shrink under a running batch, so every "n of N" the run
    # displays asks for the current figure rather than holding the one from
    # the start.
    def run_total(self) -> int: ...


def check_for_cancel(host: ProgressHost) -> None:
    if host.cancel_requested:
        raise CancelledByUser("Cancelled by user.")


def wait_if_paused(host: ProgressHost) -> float:
    """Block until the host's pause_event is set. Check for cancel while waiting.

    Returns the seconds spent blocked, so a caller timing its own work can
    take the pause back out again. Speed and time-remaining divide work by
    elapsed time, and a pause is not work.

    Measured on time.time(), the clock every elapsed figure in the app is
    measured on. Both ends of the subtraction then move together, so the
    pause comes out exactly as long as the caller's own clock saw it.
    """
    blocked_from = None
    while not host.pause_event.is_set():
        if blocked_from is None:
            blocked_from = time.time()
        check_for_cancel(host)
        # "Stop after current" must not be swallowed by the pause. The batch
        # loop breaks on stop_requested right after this returns; the in-file
        # call sites (per segment, diarization, output writing) instead carry
        # on to finish the current file, which is exactly what the button
        # promises. Without this a paused run that is then asked to stop waits
        # forever, showing "Will stop after the current file." and a blinking
        # [PAUSED] at the same time.
        if host.stop_requested:
            # Pair the "paused" already posted below: the GUI subtracts
            # paused time from the elapsed clock and only "resumed" restarts
            # it, so the two events are always posted as a pair.
            host.post_event("resumed")
            return time.time() - blocked_from
        host.post_event("paused")
        time.sleep(0.15)
    # Cancel can land between the last in-loop check and the resume; without
    # this, "Cancel" pressed while paused would let the worker start (and
    # preconvert) the next file before taking effect.
    check_for_cancel(host)
    # Posted on every call, paused or not: the GUI restarts its elapsed clock
    # on "resumed" and nothing else, so this must never become conditional.
    host.post_event("resumed")
    return 0.0 if blocked_from is None else time.time() - blocked_from
