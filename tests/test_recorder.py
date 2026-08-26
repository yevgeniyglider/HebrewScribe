"""Regression tests for the live recorder's shutdown and lifecycle invariants.

- Stop must not drop speech segments already queued or being flushed.
- The VAD thread must close the microphone stream on every exit path.
- stop(wait=False) (window close) must never block on thread joins.
"""

import threading

import numpy as np


class _EventSink:
    def __init__(self):
        self.events = []

    def __call__(self, kind, **payload):
        self.events.append((kind, payload))

    def kinds(self):
        return [k for k, _ in self.events]


class _FakeSeg:
    def __init__(self, text):
        self.text = text


class _FakeModel:
    def transcribe(self, audio, **kwargs):
        return iter([_FakeSeg("hello")]), None


class _FakeStream:
    def __init__(self):
        self.stopped = False
        self.closed = False

    def stop(self):
        self.stopped = True

    def close(self):
        self.closed = True


def _make_recorder(sink):
    from hebrewscribe.recorder import LiveRecorder
    return LiveRecorder(event_callback=sink, language="en",
                        model_spec="dummy", device="cpu", compute_type="int8")


# ---------------------------------------------------------------------------
# Stop must not drop queued/flushed segments
# ---------------------------------------------------------------------------

def test_transcriber_drains_queue_after_stop():
    """Segments already in the queue when Stop hits must still transcribe:
    the loop exits on the sentinel, never on stop_flag."""
    sink = _EventSink()
    rec = _make_recorder(sink)
    rec._load_transcription_model = lambda: setattr(rec, "_model", _FakeModel())

    rec._transcribe_queue.put(np.zeros(1600, dtype=np.float32))
    rec._transcribe_queue.put(np.zeros(1600, dtype=np.float32))
    rec._transcribe_queue.put(None)  # sentinel (normally from the VAD thread)
    rec._stop_flag.set()             # Stop was already clicked
    rec._recording = False

    rec._transcribe_thread_func()

    texts = [p for k, p in sink.events if k == "rec_text"]
    assert len(texts) == 2, f"queued segments dropped: {sink.events}"


def test_stop_sends_no_transcribe_sentinel():
    """stop() must only wake the VAD thread (audio sentinel); the transcribe
    sentinel comes from the VAD thread's finally AFTER it flushed."""
    sink = _EventSink()
    rec = _make_recorder(sink)
    rec._recording = True

    rec.stop()

    assert rec._audio_queue.get_nowait() is None
    assert rec._transcribe_queue.empty(), \
        "stop() queued a transcribe sentinel ahead of the VAD flush"
    assert "rec_stopped" in sink.kinds()


def test_stop_wait_false_skips_join():
    """stop(wait=False) (window close) must not join threads."""
    sink = _EventSink()
    rec = _make_recorder(sink)
    rec._recording = True

    never_joined = threading.Thread(target=lambda: threading.Event().wait(30),
                                    daemon=True)
    never_joined.start()
    rec._vad_thread = never_joined

    import time
    t0 = time.monotonic()
    rec.stop(wait=False)
    assert time.monotonic() - t0 < 1.0, "stop(wait=False) blocked on a join"
    assert "rec_stopped" in sink.kinds()


# ---------------------------------------------------------------------------
# The VAD thread must close the mic on every exit path
# ---------------------------------------------------------------------------

def test_vad_thread_closes_stream_on_exit():
    sink = _EventSink()
    rec = _make_recorder(sink)
    stream = _FakeStream()
    rec._load_vad = lambda: setattr(rec, "_vad_iterator", object())
    rec._start_audio_stream = lambda: setattr(rec, "_stream", stream)

    rec._audio_queue.put(None)  # break the loop immediately
    rec._vad_thread_func()

    assert stream.closed, "mic stream left open after VAD thread exit"
    assert rec._transcribe_queue.get_nowait() is None  # sentinel forwarded


def test_vad_thread_skips_mic_when_stop_already_set():
    """A fast model-load failure sets stop_flag before the mic opens —
    the VAD thread must then never start the stream."""
    sink = _EventSink()
    rec = _make_recorder(sink)
    opened = []
    rec._load_vad = lambda: None
    rec._start_audio_stream = lambda: opened.append(True)

    rec._stop_flag.set()
    rec._vad_thread_func()

    assert not opened, "microphone opened even though stop_flag was set"
    assert rec._transcribe_queue.get_nowait() is None


# ---------------------------------------------------------------------------
# Model download must survive a build with no stderr
# ---------------------------------------------------------------------------

def test_dictation_download_passes_a_progress_class():
    """The packaged app has no sys.stderr, so huggingface_hub's own progress
    bar cannot be allowed to draw. Every download call supplies tqdm_class."""
    import sys

    from hebrewscribe import recorder as R

    captured = {}

    def fake_snapshot_download(repo_id=None, **kwargs):
        captured["repo_id"] = repo_id
        captured["tqdm_class"] = kwargs.get("tqdm_class")
        # Exercise the class the way huggingface_hub does, with no stderr.
        if captured["tqdm_class"] is not None:
            bar = captured["tqdm_class"](total=10, desc="model.bin")
            bar.update(5)
            bar.update(5)
            bar.close()
        return "/tmp/model"

    class _FakeWhisper:
        def WhisperModel(self, path, **kwargs):
            return object()

    sink = _EventSink()
    rec = _make_recorder(sink)
    rec._model_spec = "acme/some-model"

    real_stderr, real_stdout = sys.stderr, sys.stdout
    fake_hub = type("m", (), {"snapshot_download": staticmethod(fake_snapshot_download)})
    sys.modules["huggingface_hub"] = fake_hub
    sys.modules["faster_whisper"] = _FakeWhisper()
    try:
        sys.stderr = None
        sys.stdout = None
        rec._load_transcription_model()
    finally:
        sys.stderr, sys.stdout = real_stderr, real_stdout
        del sys.modules["huggingface_hub"]
        del sys.modules["faster_whisper"]

    assert captured["repo_id"] == "acme/some-model"
    assert captured["tqdm_class"] is not None, "no tqdm_class: the bar would hit sys.stderr"
    msgs = [p.get("message") for k, p in sink.events if k == "rec_status"]
    assert any("50%" in str(m) for m in msgs), msgs
    assert any("100%" in str(m) for m in msgs), msgs


def test_progress_class_reports_bytes_without_a_console():
    """make_progress_tqdm's class must satisfy the tqdm surface thread_map
    uses and never touch a stream."""
    import sys

    from hebrewscribe.worker import make_progress_tqdm

    seen = []
    cls = make_progress_tqdm(lambda n, total, desc: seen.append((n, total, desc)))

    real_stderr = sys.stderr
    try:
        sys.stderr = None
        with cls(total=4, desc="x") as bar:
            bar.set_description("model.bin")
            bar.update(4)
            bar.refresh()
            bar.clear()
            bar.moveto(1)
            bar.display()
        assert cls.get_lock() is not None
        cls.set_lock(cls.get_lock())
    finally:
        sys.stderr = real_stderr

    assert seen == [(4, 4, "model.bin")]


# ---------------------------------------------------------------------------
# A microphone that stops delivering, and a Stop that outlasts its join
# ---------------------------------------------------------------------------

def test_a_stalled_microphone_is_reported_once():
    """An unplugged device stops delivering without raising, and the panel
    went on saying "speak now" over a stream that had gone quiet for good."""
    import time as _time

    from hebrewscribe import recorder as R

    sink = _EventSink()
    rec = _make_recorder(sink)
    rec._mic_last_chunk = _time.monotonic() - (R.MIC_STALL_SECONDS + 1)
    rec._check_for_stalled_mic()
    rec._check_for_stalled_mic()          # still stalled: no second complaint
    errors = [p["message"] for k, p in sink.events if k == "rec_error"]
    assert len(errors) == 1, errors
    assert "microphone" in errors[0].lower()


def test_a_stall_is_not_reported_before_the_stream_opens():
    sink = _EventSink()
    rec = _make_recorder(sink)
    assert rec._mic_last_chunk is None
    rec._check_for_stalled_mic()
    assert [k for k, _ in sink.events] == []


def test_a_brief_gap_is_not_a_stall():
    import time as _time
    sink = _EventSink()
    rec = _make_recorder(sink)
    rec._mic_last_chunk = _time.monotonic()
    rec._check_for_stalled_mic()
    assert [k for k, _ in sink.events] == []


def test_a_recovered_microphone_can_be_reported_again():
    import time as _time

    from hebrewscribe import recorder as R

    sink = _EventSink()
    rec = _make_recorder(sink)
    rec._mic_last_chunk = _time.monotonic() - (R.MIC_STALL_SECONDS + 1)
    rec._check_for_stalled_mic()
    # A chunk arrives: the VAD loop clears the flag and restarts the clock.
    rec._mic_last_chunk = _time.monotonic()
    rec._mic_stall_reported = False
    rec._mic_last_chunk = _time.monotonic() - (R.MIC_STALL_SECONDS + 1)
    rec._check_for_stalled_mic()
    assert len([k for k, _ in sink.events if k == "rec_error"]) == 2


class _StuckThread:
    name = "rec-transcribe"

    def is_alive(self):
        return True

    def join(self, timeout=None):
        return None


def test_stop_says_so_when_a_thread_outlasts_its_join():
    """Stop hands the panel back to the user, who may copy or save at once.
    A transcriber still working on the last sentence has to be announced."""
    sink = _EventSink()
    rec = _make_recorder(sink)
    rec._recording = True
    rec._vad_thread = None
    rec._transcribe_thread = _StuckThread()
    rec.stop(wait=True)
    kinds = sink.kinds()
    assert "rec_status" in kinds
    statuses = [p["message"] for k, p in sink.events if k == "rec_status"]
    assert any("last sentence" in m for m in statuses), statuses
    stopped = [p for k, p in sink.events if k == "rec_stopped"]
    assert stopped and stopped[0].get("finished") is False


def test_a_clean_stop_reports_itself_finished():
    sink = _EventSink()
    rec = _make_recorder(sink)
    rec._recording = True
    rec._vad_thread = None
    rec._transcribe_thread = None
    rec.stop(wait=True)
    stopped = [p for k, p in sink.events if k == "rec_stopped"]
    assert stopped and stopped[0].get("finished") is True
    assert [p["message"] for k, p in sink.events if k == "rec_status"] == []


def test_the_permission_hint_names_this_platform():
    import sys as _sys

    from hebrewscribe.recorder import privacy_settings_name

    name = privacy_settings_name()
    assert name
    if _sys.platform == "win32":
        assert "System Settings" not in name
        assert "Windows" in name
    elif _sys.platform == "darwin":
        assert "System Settings" in name
