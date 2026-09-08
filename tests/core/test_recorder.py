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
    from hebrewscribe.core.recorder import LiveRecorder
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

    from hebrewscribe.core import recorder as R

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
    pcts = [p.get("percent") for k, p in sink.events
            if k == "rec_status" and p.get("code") == "downloading"]
    assert any(m == 50 for m in pcts), pcts
    assert any(m == 100 for m in pcts), pcts


def test_progress_class_reports_bytes_without_a_console():
    """make_progress_tqdm's class must satisfy the tqdm surface thread_map
    uses and never touch a stream."""
    import sys

    from hebrewscribe.core.worker import make_progress_tqdm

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


def test_a_growing_byte_total_holds_the_percentage_back():
    """huggingface_hub shares one byte bar across the files of a snapshot and
    counts each file\'s size into the total as that file\'s metadata arrives. A
    small file that registers and finishes first would otherwise be reported as
    the whole download, and the figure would fall back afterwards."""
    from hebrewscribe.core.worker import make_progress_tqdm

    seen = []
    cls = make_progress_tqdm(lambda n, total, desc: seen.append((n, total, desc)))
    bar = cls(total=0, initial=0, desc="Downloading (incomplete total...)")

    bar.total += 357                # config.json is counted...
    bar.update(357)                 # ...and finishes
    assert seen == [], seen

    bar.total += 1_620_000_000      # model.bin is counted
    bar.update(1_000_000)
    assert seen == [], seen


def test_a_settled_byte_total_reports_again(monkeypatch):
    """The figure waits for the total to stand still; it is not given up on."""
    from hebrewscribe.core import worker as W

    monkeypatch.setattr(W, "_TOTAL_SETTLE_SECONDS", 0.0)
    seen = []
    cls = W.make_progress_tqdm(lambda n, total, desc: seen.append((n, total, desc)))
    bar = cls(total=0, initial=0, desc="model.bin")

    bar.total += 1_000
    bar.update(100)
    assert seen == []

    bar.update(100)
    assert seen == [(200, 1000, "model.bin")], seen


# ---------------------------------------------------------------------------
# A microphone that stops delivering, and a Stop that outlasts its join
# ---------------------------------------------------------------------------

def test_a_stalled_microphone_keeps_saying_so():
    """The transcription thread posts its own status on the same label, so a
    stall said once can be painted over and the panel goes back to offering
    to listen. It is repeated while it lasts, not announced once."""
    import time as _time

    from hebrewscribe.core import recorder as R

    sink = _EventSink()
    rec = _make_recorder(sink)
    rec._mic_last_chunk = _time.monotonic() - (R.MIC_STALL_SECONDS + 1)
    rec._check_for_stalled_mic()
    rec._check_for_stalled_mic()          # too soon: no nagging
    assert len([k for k, _ in sink.events if k == "rec_error"]) == 1
    assert rec._mic_stalled is True

    # Once the repeat interval has passed, it reclaims the label.
    rec._mic_stall_reported_at = _time.monotonic() - (R.MIC_STALL_REPEAT_SECONDS + 1)
    rec._check_for_stalled_mic()
    assert len([k for k, _ in sink.events if k == "rec_error"]) == 2


def test_a_stalled_microphone_is_not_told_it_is_listening():
    """The competing status from the transcription thread is what silently
    undid the report."""
    import numpy as _np

    sink = _EventSink()
    rec = _make_recorder(sink)
    rec._load_transcription_model = lambda: setattr(rec, "_model", _FakeModel())
    rec._recording = True
    rec._mic_stall_reported_at = 1.0
    rec._transcribe_queue.put(_np.zeros(1600, dtype=_np.float32))
    rec._transcribe_queue.put(None)
    rec._transcribe_thread_func()
    statuses = [p["code"] for k, p in sink.events if k == "rec_status"]
    assert "speak_now" not in statuses, statuses


def test_a_microphone_that_comes_back_says_so():
    sink = _EventSink()
    rec = _make_recorder(sink)
    rec._model_ready.set()
    rec._mic_stall_reported_at = 1.0
    rec._note_audio_arrived()
    assert rec._mic_stalled is False
    assert rec._mic_stall_reported_at is None
    statuses = [p["code"] for k, p in sink.events if k == "rec_status"]
    assert statuses == ["speak_now"]


def test_a_microphone_that_comes_back_before_the_model_is_loaded():
    """The panel only offers to listen once the model is loaded, and a stall
    can outlast a slow first load."""
    sink = _EventSink()
    rec = _make_recorder(sink)
    rec._mic_stall_reported_at = 1.0
    rec._note_audio_arrived()
    statuses = [p["code"] for k, p in sink.events if k == "rec_status"]
    assert statuses == ["model_preparing"]


def test_an_ordinary_chunk_says_nothing():
    sink = _EventSink()
    rec = _make_recorder(sink)
    rec._mic_last_chunk = 1.0
    rec._note_audio_arrived()
    assert sink.events == []
    assert rec._mic_last_chunk > 1.0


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

    from hebrewscribe.core import recorder as R

    sink = _EventSink()
    rec = _make_recorder(sink)
    rec._mic_last_chunk = _time.monotonic() - (R.MIC_STALL_SECONDS + 1)
    rec._check_for_stalled_mic()
    rec._note_audio_arrived()             # the device came back
    rec._mic_last_chunk = _time.monotonic() - (R.MIC_STALL_SECONDS + 1)
    rec._check_for_stalled_mic()          # and went away again
    assert len([k for k, _ in sink.events if k == "rec_error"]) == 2


class _StuckThread:
    name = "rec-transcribe"

    def is_alive(self):
        return True

    def join(self, timeout=None):
        return None


def test_stop_says_so_when_a_sentence_is_still_being_transcribed():
    """Stop hands the panel back to the user, who may copy or save at once.
    A segment the transcriber has not finished has to be announced."""
    sink = _EventSink()
    rec = _make_recorder(sink)
    rec._recording = True
    rec._vad_thread = None
    rec._transcribe_thread = _StuckThread()
    rec._queue_segment(np.zeros(1600, dtype=np.float32))
    rec.stop(wait=True)
    statuses = [p["code"] for k, p in sink.events if k == "rec_status"]
    assert "finishing_sentence" in statuses, statuses
    stopped = [p for k, p in sink.events if k == "rec_stopped"]
    assert stopped and stopped[0].get("finished") is False


def test_stop_promises_no_sentence_while_a_model_is_still_loading():
    """The joins cover their thread's whole life, setup included, and a first
    dictation spends minutes fetching a model. Nothing was spoken there, so
    nothing is owed: the panel is told the session stopped."""
    sink = _EventSink()
    rec = _make_recorder(sink)
    rec._recording = True
    rec._vad_thread = None
    rec._transcribe_thread = _StuckThread()   # still fetching the model
    rec.stop(wait=True)
    statuses = [p["code"] for k, p in sink.events if k == "rec_status"]
    assert statuses == [], statuses
    stopped = [p for k, p in sink.events if k == "rec_stopped"]
    assert stopped and stopped[0].get("finished") is True


def test_stop_says_nothing_over_a_session_an_error_already_ended():
    """A microphone that will not open ends the session from the VAD thread
    while the transcription model is still downloading. Stop can be inside
    its joins by then, and the error is the only news worth the label."""
    sink = _EventSink()
    rec = _make_recorder(sink)
    rec._recording = True
    rec._vad_thread = None
    rec._transcribe_thread = _StuckThread()
    rec._queue_segment(np.zeros(1600, dtype=np.float32))
    rec._fail("Could not open microphone: device busy")
    # The interleaving pinned here: Stop is already past its own
    # is_recording check when the failure lands, so that flag alone cannot
    # tell it the session is over.
    rec._recording = True
    marker = len(sink.events)
    rec.stop(wait=True)
    assert sink.events[marker:] == [], sink.events[marker:]


def test_stop_counts_the_sentence_the_transcriber_already_took():
    """The segment being transcribed has already left the queue, and it is
    exactly the one Stop waits for. A count taken from the queue would call
    the panel finished while the user's last sentence was still arriving."""
    sink = _EventSink()
    rec = _make_recorder(sink)
    rec._recording = True
    rec._vad_thread = None
    rec._transcribe_thread = _StuckThread()
    rec._queue_segment(np.zeros(1600, dtype=np.float32))
    rec._transcribe_queue.get_nowait()      # the transcriber took it
    assert rec._transcribe_queue.empty()
    rec.stop(wait=True)
    statuses = [p["code"] for k, p in sink.events if k == "rec_status"]
    assert "finishing_sentence" in statuses, statuses
    stopped = [p for k, p in sink.events if k == "rec_stopped"]
    assert stopped and stopped[0].get("finished") is False


def test_the_promised_sentence_takes_its_own_notice_down():
    """The panel holds "still finishing" open for a sentence Stop could not
    wait for, and nothing else writes to that line once the session has
    ended. Whoever delivers the sentence puts the line right."""
    sink = _EventSink()
    rec = _make_recorder(sink)
    rec._model = _FakeModel()
    rec._load_transcription_model = lambda: None
    rec._recording = True
    rec._vad_thread = None
    rec._transcribe_thread = _StuckThread()
    rec._queue_segment(np.zeros(1600, dtype=np.float32))
    rec.stop(wait=True)
    assert any(p.get("code") == "finishing_sentence"
               for k, p in sink.events if k == "rec_status")

    # The transcriber gets through the segment it was holding.
    rec._transcribe_queue.put(None)
    rec._transcribe_thread_func()

    statuses = [p["code"] for k, p in sink.events if k == "rec_status"]
    assert statuses[-1] == "stopped", statuses
    assert any(k == "rec_text" for k, _ in sink.events), \
        "the sentence itself never arrived"


def test_a_sentence_that_was_never_promised_says_nothing_extra():
    """A session that ended cleanly already said so, and a segment finishing
    afterwards must not announce it a second time."""
    sink = _EventSink()
    rec = _make_recorder(sink)
    rec._model = _FakeModel()
    rec._load_transcription_model = lambda: None
    rec._recording = True
    rec._vad_thread = None
    rec._transcribe_thread = None
    rec.stop(wait=True)
    before = len([1 for k, p in sink.events
                  if k == "rec_status" and p["code"] == "stopped"])
    rec._queue_segment(np.zeros(1600, dtype=np.float32))
    rec._transcribe_queue.put(None)
    rec._transcribe_thread_func()
    after = len([1 for k, p in sink.events
                 if k == "rec_status" and p["code"] == "stopped"])
    assert after == before, "the end was announced twice"


def test_a_new_session_owes_no_sentence_from_the_last_one():
    """start() clears the queues, and the count of segments on their way is
    part of that state. A session that ended with one still queued must not
    make the next Stop promise a sentence nobody spoke."""
    sink = _EventSink()
    rec = _make_recorder(sink)
    rec._queue_segment(np.zeros(1600, dtype=np.float32))
    rec._transcribe_thread_func = lambda: None
    rec._vad_thread_func = lambda: None

    rec.start()

    assert rec._sentence_in_flight is False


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

    from hebrewscribe.core.recorder import privacy_settings_name

    name = privacy_settings_name()
    assert name
    if _sys.platform == "win32":
        assert "System Settings" not in name
        assert "Windows" in name
    elif _sys.platform == "darwin":
        assert "System Settings" in name


def test_the_progress_class_lets_a_download_failure_through():
    """huggingface_hub collects the per-file downloads by iterating this
    class. A wrapper that reports itself empty retrieves none of their
    results, so a failed transfer is never raised — the model comes back
    half-fetched and reported as complete, and the batch answers by wiping
    the model cache as if it were corrupt."""
    from tqdm.contrib.concurrent import thread_map

    from hebrewscribe.core.worker import make_progress_tqdm

    def boom(x):
        if x == 3:
            raise OSError(28, "No space left on device")
        return x

    cls = make_progress_tqdm(lambda n, total, desc: None)
    try:
        thread_map(boom, [1, 2, 3, 4, 5], tqdm_class=cls, max_workers=3)
    except OSError:
        pass
    else:
        raise AssertionError("the download failure was swallowed")


def test_the_progress_class_still_returns_the_good_path():
    from tqdm.contrib.concurrent import thread_map

    from hebrewscribe.core.worker import make_progress_tqdm

    cls = make_progress_tqdm(lambda n, total, desc: None)
    assert thread_map(lambda x: x * 2, [1, 2, 3],
                      tqdm_class=cls, max_workers=2) == [2, 4, 6]


def test_the_progress_class_wraps_a_plain_iterable():
    from hebrewscribe.core.worker import make_progress_tqdm
    cls = make_progress_tqdm(lambda n, total, desc: None)
    assert list(cls(["a", "b", "c"], total=3)) == ["a", "b", "c"]
    assert list(cls(total=0)) == []


def test_the_stop_sentinel_is_not_a_microphone_coming_back():
    """The sentinel that ends the VAD loop is Stop, not audio. Counting it as
    a live chunk announced a recovered microphone as the session ended."""
    sink = _EventSink()
    rec = _make_recorder(sink)
    rec._load_vad = lambda: setattr(rec, "_vad_iterator", object())
    rec._start_audio_stream = lambda: None
    rec._mic_stall_reported_at = 1.0

    rec._audio_queue.put(None)
    rec._vad_thread_func()

    assert rec._mic_stalled is True
    assert rec._mic_last_chunk is None


# ---------------------------------------------------------------------------
# A cached model is used where it lies
# ---------------------------------------------------------------------------

def _cached_ct2_dir(root):
    """A directory that satisfies the engine's rule for a usable model."""
    from hebrewscribe.core.models import MIN_MODEL_BIN_BYTES
    from hebrewscribe.core.worker import _CT2_REQUIRED_FILES

    root.mkdir(parents=True, exist_ok=True)
    for name in _CT2_REQUIRED_FILES:
        (root / name).write_text("{}", encoding="utf-8")
    (root / "model.bin").write_bytes(b"x" * (MIN_MODEL_BIN_BYTES + 1))
    return root


def _fake_hub(recorder_calls, probe_result, download_result):
    """A huggingface_hub whose snapshot_download records how it was asked."""
    import types

    def snapshot_download(repo_id=None, **kwargs):
        recorder_calls.append({"repo_id": repo_id, **kwargs})
        if kwargs.get("local_files_only"):
            if probe_result is None:
                raise OSError("not cached")
            return str(probe_result)
        return str(download_result)

    module = types.ModuleType("huggingface_hub")
    module.snapshot_download = snapshot_download
    return module


def _fake_faster_whisper(loaded):
    import types

    class WhisperModel:
        def __init__(self, path, **kwargs):
            loaded.append(path)

    module = types.ModuleType("faster_whisper")
    module.WhisperModel = WhisperModel
    return module


def test_a_cached_model_loads_without_reaching_the_hub(tmp_path):
    """A model already on disk is loaded from where it lies. The one call
    made is the offline probe, and nothing claims to be downloading — the
    status the user reads through it is the model-loading line already
    posted before the load begins."""
    from unittest.mock import patch

    cached = _cached_ct2_dir(tmp_path / "snapshot")
    calls, loaded = [], []

    sink = _EventSink()
    rec = _make_recorder(sink)
    rec._model_spec = "acme/some-model"

    with patch.dict("sys.modules", {
            "huggingface_hub": _fake_hub(calls, cached, tmp_path / "fetched"),
            "faster_whisper": _fake_faster_whisper(loaded)}):
        rec._load_transcription_model()

    downloading = [p for k, p in sink.events
                   if k == "rec_status" and p.get("code") == "downloading"]
    assert downloading == [], downloading
    assert len(calls) == 1, calls
    assert calls[0].get("local_files_only") is True, calls[0]
    assert loaded == [str(cached)], loaded


def test_a_model_not_yet_cached_is_still_downloaded(tmp_path):
    """The probe is a fast path, not a refusal: with nothing cached the
    download runs, says so, and asks only for the files a model needs."""
    from unittest.mock import patch

    fetched = _cached_ct2_dir(tmp_path / "fetched")
    calls, loaded = [], []

    sink = _EventSink()
    rec = _make_recorder(sink)
    rec._model_spec = "acme/some-model"

    with patch.dict("sys.modules", {
            "huggingface_hub": _fake_hub(calls, None, fetched),
            "faster_whisper": _fake_faster_whisper(loaded)}):
        rec._load_transcription_model()

    specs = [p.get("spec") for k, p in sink.events
             if k == "rec_status" and p.get("code") == "downloading"]
    assert "acme/some-model" in specs, sink.events
    assert len(calls) == 2, calls
    assert calls[1].get("tqdm_class") is not None, calls[1]
    assert calls[1].get("allow_patterns"), calls[1]
    assert loaded == [str(fetched)], loaded


def test_both_model_loads_ask_the_cache_the_same_question(tmp_path):
    """The batch path and the live one probe with one set of arguments. Two
    copies of this question drift, and the copy that drifts goes online.

    The offline calls are picked out by their own flag rather than by
    position, so a path that stops probing fails here for having no probe
    rather than for having a different first call.
    """
    from unittest.mock import MagicMock, patch

    from hebrewscribe.core.worker import _download_with_progress

    cached = _cached_ct2_dir(tmp_path / "snapshot")

    def record(calls):
        return _fake_hub(calls, cached, cached)

    def probes_in(calls):
        return [c for c in calls if c.get("local_files_only")]

    batch_calls = []
    with patch.dict("sys.modules", {"huggingface_hub": record(batch_calls)}):
        _download_with_progress(MagicMock(), "acme/some-model")

    live_calls, loaded = [], []
    sink = _EventSink()
    rec = _make_recorder(sink)
    rec._model_spec = "acme/some-model"
    with patch.dict("sys.modules", {
            "huggingface_hub": record(live_calls),
            "faster_whisper": _fake_faster_whisper(loaded)}):
        rec._load_transcription_model()

    batch, live = probes_in(batch_calls), probes_in(live_calls)
    assert len(batch) == 1, batch_calls
    assert len(live) == 1, live_calls
    assert batch == live, (batch, live)


def test_nothing_cached_is_not_reported_as_an_unfinished_download(tmp_path):
    """A first install has no half-finished fetch to resume, and must not be
    told it has one. The cache lookup answers three ways, and the two that
    return no path mean different things: one resumes, one starts."""
    from unittest.mock import MagicMock, patch

    from hebrewscribe.core.worker import _download_with_progress

    fetched = _cached_ct2_dir(tmp_path / "fetched")
    calls = []
    host = MagicMock()

    with patch.dict("sys.modules", {
            "huggingface_hub": _fake_hub(calls, None, fetched)}):
        result = _download_with_progress(host, "acme/some-model")

    messages = [c.kwargs.get("message", "")
                for c in host.post_event.call_args_list
                if c.args and c.args[0] == "log"]
    assert result == str(fetched), result
    assert not any("incomplete" in m.lower() for m in messages), messages
    assert not any("already cached" in m.lower() for m in messages), messages
    assert any("downloading" in m.lower() for m in messages), messages


def test_a_cache_lookup_that_cannot_answer_falls_through_to_the_fetch(tmp_path):
    """The lookup is an optimisation, never a gate. Whatever it fails on —
    an unreadable folder, a path that went away under it — the model is
    fetched and the load goes on."""
    from unittest.mock import MagicMock, patch

    from hebrewscribe.core import worker

    fetched = _cached_ct2_dir(tmp_path / "fetched")
    calls = []
    host = MagicMock()

    def boom(_dir):
        raise RuntimeError("cannot read the cache")

    with patch.dict("sys.modules", {
            "huggingface_hub": _fake_hub(calls, fetched, fetched)}), \
            patch.object(worker, "_model_bin_status", boom):
        result = worker._download_with_progress(host, "acme/some-model")

    assert result == str(fetched), result
    messages = [c.kwargs.get("message", "")
                for c in host.post_event.call_args_list
                if c.args and c.args[0] == "log"]
    assert any("downloading" in m.lower() for m in messages), messages
    assert not any("incomplete" in m.lower() for m in messages), messages
