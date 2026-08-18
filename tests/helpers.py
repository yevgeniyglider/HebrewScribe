"""Shared test utilities: MockApp and helpers used across test modules."""

import queue
import tempfile
import threading
from pathlib import Path


def symlinks_available():
    """Whether this process may create symlinks.

    Creating one is a privileged operation on Windows unless Developer Mode is
    enabled, so layout tests that need a real link are skipped rather than
    failed where the privilege is absent.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        target = Path(tmpdir) / "target"
        target.write_bytes(b"")
        try:
            (Path(tmpdir) / "link").symlink_to(target)
        except (OSError, NotImplementedError):
            return False
    return True


SYMLINKS_AVAILABLE = symlinks_available()
NEEDS_SYMLINKS = "creating a symlink requires a privilege this runner lacks"


class MockApp:
    """Minimal mock implementing the WorkerHost protocol.

    Used by test_worker.py (unit tests with mocked models) and
    test_e2e.py (integration test with real models).
    """

    def __init__(self, files=None):
        self.event_queue = queue.Queue()
        self.pause_event = threading.Event()
        self.pause_event.set()  # not paused
        self.stop_requested = False
        self.cancel_requested = False
        self.events = []
        self._files = list(files) if files else []

    def post_event(self, kind, **payload):
        self.events.append((kind, payload))

    def next_file(self):
        """Return the next file from the queue, or None if empty."""
        return self._files.pop(0) if self._files else None
