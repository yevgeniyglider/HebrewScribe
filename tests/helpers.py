"""Shared test utilities: MockApp and helpers used across test modules."""

import queue
import tempfile
import threading
import types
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


class _CudaDeviceProperties:
    """Strict stand-in for torch's device-properties object.

    Only the fields torch actually exposes resolve here. A MagicMock answers
    to any attribute, which would let a wrong field name look like a working
    probe against code that raises on a real device.
    """

    def __init__(self, total_memory):
        self.total_memory = total_memory
        self.name = "Fake GPU"
        self.major, self.minor = 8, 6

    def __getattr__(self, item):
        raise AttributeError(
            f"torch device properties have no attribute {item!r}")


def fake_cuda_torch(free_gb, total_gb=None):
    """A torch module stub reporting an available CUDA device.

    Shared so every GPU test probes the same field names the real library
    exposes. Attribute lookups outside that set raise, which is the point.
    """
    total_gb = total_gb if total_gb is not None else free_gb * 2
    free_bytes = int(free_gb * (1024 ** 3))
    total_bytes = int(total_gb * (1024 ** 3))
    props = _CudaDeviceProperties(total_bytes)
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        current_device=lambda: 0,
        get_device_name=lambda idx=0: props.name,
        get_device_properties=lambda idx=0: props,
        mem_get_info=lambda idx=0: (free_bytes, total_bytes),
        memory_allocated=lambda idx=0: 0,
    )
    return torch


def install_file_queue(host, paths=(), statuses=None):
    """Give a harness the real FileQueue under the app's attribute names.

    Borrowed TranscriberApp methods reach the queue as ``self._queue``; the
    aliases keep every harness assertion that reads the plain attributes
    working against the same objects.
    """
    from hebrewscribe.core.session import FileQueue
    q = FileQueue()
    q.paths.extend(paths)
    if statuses:
        q.status.update(statuses)
    host._queue = q
    host.file_paths = q.paths
    host.file_status = q.status
    host._queue_lock = q.lock
    host._claimed_paths = q.claimed
    host._run_started_paths = q.run_started
    # Display-only, and empty unless a test puts something in it: the files
    # whose length the probe could not read. A row consults it for the word
    # it shows, so every harness that renders a row needs it to exist.
    host.file_unreadable = set()
    # Display-only too: the speaker labels each file's run produced, which
    # is what the text panel's header counts.
    host.file_speakers = {}
    return q


def install_row_images(host):
    """Stand in for the pictures a queue row carries, named by what they are.

    The real ones are composed from PNGs by ``_build_row_images``, which needs
    a display; a harness only has to tell them apart, so each is the string
    "<kind>+grip" or "<kind>+spacer".
    """
    host._row_images = {
        (kind, movable): f"{kind}+{'grip' if movable else 'spacer'}"
        for kind in ("audio", "video") for movable in (False, True)}
    return host._row_images


def as_result(payload):
    """Build a TranscriptionResult from a legacy result mapping.

    The inverse of TranscriptionResult.to_payload, so a test written against
    the old dict shape keeps describing the same file.
    """
    from hebrewscribe.core.worker import TranscriptionResult
    core = {"text", "segments", "language", "speakers"}
    return TranscriptionResult(
        text=payload.get("text", ""),
        segments=list(payload.get("segments", [])),
        language=payload.get("language"),
        speakers=payload.get("speakers"),
        payload_extra={k: v for k, v in payload.items() if k not in core},
    )


def pretend_engine(name="pretend", **overrides):
    """An engine that exists only for a test, and the calls it receives.

    Register it with ``patch.object(engines, "ENGINES", (engine,))`` and
    every consumer sees it: the worker, the computer check, the terminal
    command and the window. Its hooks load nothing and transcribe a fixed
    line; each records ``("load", model_spec)`` or ``("transcribe", path)``
    in the returned list. Its package is this application's own, so it is
    always found and always imports. Any field can be overridden.
    """
    from hebrewscribe.core.engines import Engine
    calls = []

    def load(host, opts):
        calls.append(("load", opts.model_spec))
        return object(), "cpu"

    def transcribe(host, model, file_path, opts, device, *,
                   display_path=None, preview=None, word_timestamps=None):
        calls.append(("transcribe", str(file_path)))
        return as_result({
            "text": "pretend text",
            "segments": [{"id": 0, "start": 0.0, "end": 1.0,
                          "text": "pretend text"}],
            "language": "en",
        })

    spec = dict(
        name=name,
        package="hebrewscribe",
        hub_models=("pretend/model",),
        detect_local_models=lambda extra_roots: [],
        default_model=lambda language: "pretend/model",
        selftest_model="pretend/tiny",
        reads=frozenset({"beam_size"}),
        may_use_mps=False,
        keeps_hub_cache=False,
        needs_ffmpeg_on_path=False,
        load=load,
        transcribe=transcribe,
    )
    spec.update(overrides)
    return Engine(**spec), calls


def write_wav(path, rate=16000, channels=1, seconds=0.25):
    """Write a small valid PCM WAV clip at *path* and return the path."""
    import struct
    import wave
    n = int(rate * seconds)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        frames = b"".join(
            struct.pack("<" + "h" * channels, *([1000] * channels))
            for _ in range(n))
        wf.writeframes(frames)
    return path


def install_collapsed_reveal(host):
    """The paced reveal collapsed to its endpoint.

    Harness tests are about what text lands in the pane, not the rhythm it
    lands with — the same allowance the run-card harness makes for the bar
    animation.
    """
    from collections import deque
    host._reveal_queue = deque()
    host._reveal_after_id = None

    def _queue_reveal(line, tag):
        host.preview_text.configure(state="normal")
        host.preview_text.insert("end", line, tag)
        host.preview_text.configure(state="disabled")

    host._queue_reveal = _queue_reveal
    host._flush_reveal = lambda: None
    host._discard_reveal = lambda: None


def install_session(host):
    """Give a harness a real TranscriptionSession over its queue (or a fresh
    one), so borrowed clock and lifecycle methods have the session they read."""
    from hebrewscribe.core.session import FileQueue, TranscriptionSession
    q = getattr(host, "_queue", None) or FileQueue()
    host._session = TranscriptionSession(q, lambda kind, payload: None)
    return host._session


class MockApp:
    """Minimal mock implementing the QueueHost protocol.

    Used by test_worker.py (unit tests with mocked models) and
    test_e2e.py (integration test with real models).

    ``post_event`` enforces the event registry: every engine test that posts
    through this mock proves its kind is registered and its payload carries
    the required keys, so the registry cannot drift from the call sites.
    """

    def __init__(self, files=None):
        self.event_queue = queue.Queue()
        self.pause_event = threading.Event()
        self.pause_event.set()  # not paused
        self.stop_requested = False
        self.cancel_requested = False
        self.events = []
        self._files = list(files) if files else []
        self._started = 0

    def post_event(self, kind, **payload):
        from hebrewscribe.core import events
        assert kind in events.EVENT_KINDS, \
            f"unregistered event kind {kind!r} (register it in core/events.py)"
        missing = events.REQUIRED_KEYS[kind] - payload.keys()
        assert not missing, \
            f"event {kind!r} posted without its required keys {sorted(missing)}"
        unknown = (payload.keys() - events.REQUIRED_KEYS[kind]
                   - events.OPTIONAL_KEYS.get(kind, frozenset()))
        assert not unknown, \
            f"event {kind!r} carries unregistered keys {sorted(unknown)}"
        self.events.append((kind, payload))

    def next_file(self):
        """Return the next file from the queue, or None if empty."""
        if not self._files:
            return None
        self._started += 1
        return self._files.pop(0)

    def run_total(self):
        """How many files this run covers, as things stand.

        The real app counts what it has started plus what is still queued;
        here the queue only shrinks, so the two are the same number.
        """
        return max(1, self._started + len(self._files))
