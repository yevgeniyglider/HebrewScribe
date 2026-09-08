"""Tests for the transcription worker control flow using mocked models."""

import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from tests.helpers import (
    as_result,
    MockApp, NEEDS_SYMLINKS, SYMLINKS_AVAILABLE, fake_cuda_torch, write_wav,
)

from hebrewscribe.core.worker import (
    WindowedRate,
    RunOptions, run_transcription_worker,
    _validate_opts, _emit_progress, _normalize_segment,
    _segment_has_content,
    _completion_progress, _auto_batch_size, _get_batched_pipeline,
    _batched_pipeline_cache, preconvert_audio,
    _is_ct2_corruption_error, _find_hf_cache_dir,
    _model_bin_status, _download_with_progress, _discard_short_model_bin,
    _MIN_MODEL_BIN_BYTES, _locked_model_bin, _purge_and_reload,
    cached_model_dir, delete_cached_model,
)


WORKER_MODULE = "hebrewscribe.core.worker"
DIARIZE_MODULE = "hebrewscribe.core.diarize"

_FAKE_RESULT = {
    "text": "transcribed text",
    "segments": [{"start": 0.0, "end": 1.0, "text": "transcribed text"}],
    "language": "he",
}


def _make_opts(tmpdir, backend="faster-whisper", formats=None):
    return RunOptions(
        backend=backend,
        model_spec="tiny",
        output_dir=tmpdir,
        language="he",
        task="transcribe",
        device="cpu",
        compute_type="int8",
        beam_size=1,
        vad_filter=True,
        condition_on_previous_text=False,
        batch_size=0,
        formats=formats or ["txt"],
    )


def _make_fake_audio(tmpdir, name="test.wav"):
    """Create a fake audio file (just needs to exist, not be valid audio)."""
    p = Path(tmpdir) / name
    p.write_bytes(b"RIFF" + b"\x00" * 100)
    return str(p)


def _patch_worker(**overrides):
    """Return a stack of patches for worker module functions.

    Defaults: load_model returns a fake model, transcribe_faster returns
    _FAKE_RESULT, preconvert_audio returns the input path.
    """
    defaults = {
        "load_model": MagicMock(return_value=(MagicMock(name="fake_model"), "cpu")),
        "transcribe_faster": MagicMock(return_value=as_result(_FAKE_RESULT)),
        "transcribe_openai": MagicMock(return_value=as_result(_FAKE_RESULT)),
        "preconvert_audio": MagicMock(side_effect=lambda p: p),
        "probe_duration_seconds": MagicMock(return_value=10.0),
        "validate_audio_file": MagicMock(return_value=None),
        # Patched by default so a test run never touches the temp folder; a
        # test that cares passes its own recorder.
        "discard_preconverted": MagicMock(return_value=None),
    }
    defaults.update(overrides)
    patches = {}
    for name, mock in defaults.items():
        patches[name] = patch(f"{WORKER_MODULE}.{name}", mock)
    return patches, defaults


class TestWorkerHappyPath(unittest.TestCase):
    def test_single_file_success(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            opts = _make_opts(tmpdir)
            audio = _make_fake_audio(tmpdir)
            app = MockApp(files=[audio])
            patches, mocks = _patch_worker()
            with patches["load_model"], patches["transcribe_faster"], \
                 patches["transcribe_openai"], patches["preconvert_audio"], \
                 patches["probe_duration_seconds"], \
                 patches["validate_audio_file"]:
                run_transcription_worker(app, opts)
            kinds = [e[0] for e in app.events]
            self.assertIn("file_started", kinds)
            self.assertIn("file_finished", kinds)
            self.assertIn("done", kinds)
            done_event = [e for e in app.events if e[0] == "done"][0]
            self.assertFalse(done_event[1]["cancelled"])
            self.assertFalse(done_event[1]["stopped"])
            self.assertEqual(done_event[1]["done_count"], 1)
            self.assertEqual(done_event[1]["failed_count"], 0)

    def test_multiple_files_success(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            opts = _make_opts(tmpdir)
            files = [_make_fake_audio(tmpdir, f"test{i}.wav") for i in range(3)]
            app = MockApp(files=files)
            patches, mocks = _patch_worker()
            with patches["load_model"], patches["transcribe_faster"], \
                 patches["transcribe_openai"], patches["preconvert_audio"], \
                 patches["probe_duration_seconds"], \
                 patches["validate_audio_file"]:
                run_transcription_worker(app, opts)
            done_event = [e for e in app.events if e[0] == "done"][0]
            self.assertEqual(done_event[1]["done_count"], 3)
            self.assertEqual(done_event[1]["failed_count"], 0)

    def test_output_files_created(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            opts = _make_opts(tmpdir, formats=["txt", "srt"])
            audio = _make_fake_audio(tmpdir, "hello.wav")
            app = MockApp(files=[audio])
            patches, mocks = _patch_worker()
            with patches["load_model"], patches["transcribe_faster"], \
                 patches["transcribe_openai"], patches["preconvert_audio"], \
                 patches["probe_duration_seconds"], \
                 patches["validate_audio_file"]:
                run_transcription_worker(app, opts)
            self.assertTrue((Path(tmpdir) / "hello.txt").exists())
            self.assertTrue((Path(tmpdir) / "hello.srt").exists())


class TestTheRunReportsWhatItWrote(unittest.TestCase):
    """A finished file names the transcripts it produced.

    The collision rule can rename an output, so the names cannot be rebuilt
    from the source file and the output folder — the run is the only place
    that knows them.
    """

    def _finish(self, tmpdir, name="hello.wav", formats=("txt", "srt")):
        opts = _make_opts(tmpdir, formats=list(formats))
        app = MockApp(files=[_make_fake_audio(tmpdir, name)])
        patches, _ = _patch_worker()
        with patches["load_model"], patches["transcribe_faster"], \
             patches["transcribe_openai"], patches["preconvert_audio"], \
             patches["probe_duration_seconds"], \
             patches["validate_audio_file"]:
            run_transcription_worker(app, opts)
        return [p for k, p in app.events if k == "file_finished"][0]

    def test_every_written_file_is_named(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            payload = self._finish(tmpdir)
            self.assertEqual([Path(p).name for p in payload["outputs"]],
                             ["hello.txt", "hello.srt"])

    def test_only_the_chosen_formats_are_named(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            payload = self._finish(tmpdir, formats=("txt",))
            self.assertEqual([Path(p).name for p in payload["outputs"]],
                             ["hello.txt"])

    def test_a_renamed_output_is_named_as_it_was_written(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "hello.txt").write_text("earlier", encoding="utf-8")
            payload = self._finish(tmpdir, formats=("txt",))
            written = [Path(p) for p in payload["outputs"]]
            self.assertEqual(len(written), 1)
            self.assertNotEqual(written[0].name, "hello.txt")
            self.assertTrue(written[0].exists(),
                            f"{written[0]} was named but not written")

    def test_the_names_are_absolute_paths(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            payload = self._finish(tmpdir, formats=("txt",))
            self.assertTrue(Path(payload["outputs"][0]).is_absolute())


class TestWorkerStopAfterCurrent(unittest.TestCase):
    def test_stop_after_first_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            call_count = [0]

            def transcribe_then_stop(host, model, file_path, opts, **kwargs):
                call_count[0] += 1
                if call_count[0] >= 1:
                    app.stop_requested = True
                return as_result(_FAKE_RESULT)

            patches, mocks = _patch_worker(
                transcribe_faster=MagicMock(side_effect=transcribe_then_stop),
            )
            opts = _make_opts(tmpdir)
            files = [_make_fake_audio(tmpdir, f"f{i}.wav") for i in range(3)]
            app = MockApp(files=files)
            with patches["load_model"], patches["transcribe_faster"], \
                 patches["transcribe_openai"], patches["preconvert_audio"], \
                 patches["probe_duration_seconds"], \
                 patches["validate_audio_file"]:
                run_transcription_worker(app, opts)
            done_event = [e for e in app.events if e[0] == "done"][0]
            self.assertTrue(done_event[1].get("stopped"))
            self.assertEqual(done_event[1]["done_count"], 1)


class TestWorkerCancel(unittest.TestCase):
    def test_cancel_before_any_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            opts = _make_opts(tmpdir)
            audio = _make_fake_audio(tmpdir)
            app = MockApp(files=[audio])
            app.cancel_requested = True
            patches, mocks = _patch_worker()
            with patches["load_model"], patches["transcribe_faster"], \
                 patches["transcribe_openai"], patches["preconvert_audio"], \
                 patches["probe_duration_seconds"], \
                 patches["validate_audio_file"]:
                run_transcription_worker(app, opts)
            done_event = [e for e in app.events if e[0] == "done"][0]
            self.assertTrue(done_event[1].get("cancelled"))
            self.assertEqual(done_event[1]["done_count"], 0)

    def test_cancel_during_transcription(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            def transcribe_and_cancel(host, model, file_path, opts, **kwargs):
                app.cancel_requested = True
                return as_result(_FAKE_RESULT)

            patches, mocks = _patch_worker(
                transcribe_faster=MagicMock(side_effect=transcribe_and_cancel),
            )
            opts = _make_opts(tmpdir)
            files = [_make_fake_audio(tmpdir, f"f{i}.wav") for i in range(3)]
            app = MockApp(files=files)
            with patches["load_model"], patches["transcribe_faster"], \
                 patches["transcribe_openai"], patches["preconvert_audio"], \
                 patches["probe_duration_seconds"], \
                 patches["validate_audio_file"]:
                run_transcription_worker(app, opts)
            done_event = [e for e in app.events if e[0] == "done"][0]
            self.assertTrue(done_event[1].get("cancelled"))


class TestWorkerFileError(unittest.TestCase):
    def test_single_file_failure_continues_batch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            call_count = [0]

            def fail_first(host, model, file_path, opts, **kwargs):
                call_count[0] += 1
                if call_count[0] == 1:
                    raise RuntimeError("Simulated transcription error")
                return as_result(_FAKE_RESULT)

            patches, mocks = _patch_worker(
                transcribe_faster=MagicMock(side_effect=fail_first),
            )
            opts = _make_opts(tmpdir)
            files = [_make_fake_audio(tmpdir, f"f{i}.wav") for i in range(3)]
            app = MockApp(files=files)
            with patches["load_model"], patches["transcribe_faster"], \
                 patches["transcribe_openai"], patches["preconvert_audio"], \
                 patches["probe_duration_seconds"], \
                 patches["validate_audio_file"]:
                run_transcription_worker(app, opts)
            done_event = [e for e in app.events if e[0] == "done"][0]
            self.assertEqual(done_event[1]["done_count"], 2)
            self.assertEqual(done_event[1]["failed_count"], 1)
            failed_events = [e for e in app.events if e[0] == "file_failed"]
            self.assertEqual(len(failed_events), 1)
            message = failed_events[0][1]["error_message"]
            # The window shows this text to the user as it stands. A stack
            # belongs in the log, which already gets one.
            self.assertNotIn("Traceback (most recent call last)", message)
            self.assertIn("Simulated transcription error", message)
            logged = "\n".join(e[1]["message"] for e in app.events
                               if e[0] == "log")
            self.assertIn("Traceback (most recent call last)", logged)

    def test_all_files_fail(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            def always_fail(host, model, file_path, opts, **kwargs):
                raise RuntimeError("always fails")

            patches, mocks = _patch_worker(
                transcribe_faster=MagicMock(side_effect=always_fail),
            )
            opts = _make_opts(tmpdir)
            files = [_make_fake_audio(tmpdir, f"f{i}.wav") for i in range(2)]
            app = MockApp(files=files)
            with patches["load_model"], patches["transcribe_faster"], \
                 patches["transcribe_openai"], patches["preconvert_audio"], \
                 patches["probe_duration_seconds"], \
                 patches["validate_audio_file"]:
                run_transcription_worker(app, opts)
            done_event = [e for e in app.events if e[0] == "done"][0]
            self.assertEqual(done_event[1]["done_count"], 0)
            self.assertEqual(done_event[1]["failed_count"], 2)
            self.assertFalse(done_event[1]["cancelled"])

    def test_model_load_failure(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            patches, mocks = _patch_worker(
                load_model=MagicMock(side_effect=RuntimeError("Model not found")),
            )
            opts = _make_opts(tmpdir)
            audio = _make_fake_audio(tmpdir)
            app = MockApp(files=[audio])
            with patches["load_model"], patches["transcribe_faster"], \
                 patches["transcribe_openai"], patches["preconvert_audio"], \
                 patches["probe_duration_seconds"], \
                 patches["validate_audio_file"]:
                run_transcription_worker(app, opts)
            failed_events = [e for e in app.events if e[0] == "failed"]
            self.assertEqual(len(failed_events), 1)
            self.assertIn("Model not found", failed_events[0][1]["message"])


class TestWorkerOpenaiBackend(unittest.TestCase):
    def test_uses_openai_transcribe(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            opts = _make_opts(tmpdir, backend="openai-whisper")
            audio = _make_fake_audio(tmpdir)
            app = MockApp(files=[audio])
            patches, mocks = _patch_worker()
            with patches["load_model"], patches["transcribe_faster"], \
                 patches["transcribe_openai"], patches["preconvert_audio"], \
                 patches["probe_duration_seconds"], \
                 patches["validate_audio_file"]:
                run_transcription_worker(app, opts)
            done_event = [e for e in app.events if e[0] == "done"][0]
            self.assertEqual(done_event[1]["done_count"], 1)


class TestWorkerEventSequence(unittest.TestCase):
    def test_event_order(self):
        """Verify that events arrive in the expected order for a single file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            opts = _make_opts(tmpdir)
            audio = _make_fake_audio(tmpdir)
            app = MockApp(files=[audio])
            patches, mocks = _patch_worker()
            with patches["load_model"], patches["transcribe_faster"], \
                 patches["transcribe_openai"], patches["preconvert_audio"], \
                 patches["probe_duration_seconds"], \
                 patches["validate_audio_file"]:
                run_transcription_worker(app, opts)
            kinds = [e[0] for e in app.events]
            job_status_idx = kinds.index("job_status")
            file_started_idx = kinds.index("file_started")
            file_finished_idx = kinds.index("file_finished")
            done_idx = kinds.index("done")
            self.assertLess(job_status_idx, file_started_idx)
            self.assertLess(file_started_idx, file_finished_idx)
            self.assertLess(file_finished_idx, done_idx)


# ---------------------------------------------------------------------------
# _validate_opts
# ---------------------------------------------------------------------------

class TestValidateOpts(unittest.TestCase):
    """Tests for _validate_opts — early RunOptions validation."""

    def _good_opts(self, tmpdir, **overrides):
        base = dict(
            backend="faster-whisper", model_spec="tiny",
            output_dir=tmpdir, language="he", task="transcribe",
            device="cpu", compute_type="int8", beam_size=1,
            vad_filter=True, condition_on_previous_text=False,
            batch_size=0, formats=["txt"],
        )
        base.update(overrides)
        return RunOptions(**base)

    def test_valid_opts_passes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _validate_opts(self._good_opts(tmpdir))

    def test_invalid_backend(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(ValueError) as ctx:
                _validate_opts(self._good_opts(tmpdir, backend="unknown"))
            self.assertIn("Unknown backend", str(ctx.exception))

    def test_empty_model_spec(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(ValueError) as ctx:
                _validate_opts(self._good_opts(tmpdir, model_spec=""))
            self.assertIn("model_spec", str(ctx.exception))

    def test_beam_size_zero(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(ValueError) as ctx:
                _validate_opts(self._good_opts(tmpdir, beam_size=0))
            self.assertIn("beam_size", str(ctx.exception))

    def test_empty_formats(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(ValueError) as ctx:
                _validate_opts(self._good_opts(tmpdir, formats=[]))
            self.assertIn("formats", str(ctx.exception))

    def test_nonexistent_output_dir(self):
        with self.assertRaises(ValueError) as ctx:
            _validate_opts(self._good_opts("/no/such/path/here"))
        self.assertIn("output_dir", str(ctx.exception))

    def test_openai_backend_valid(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _validate_opts(self._good_opts(tmpdir, backend="openai-whisper"))

    def test_validation_runs_in_worker(self):
        """run_transcription_worker rejects bad opts before loading model."""
        app = MockApp(files=["/fake.wav"])
        opts = RunOptions(
            backend="bogus", model_spec="tiny", output_dir="/tmp",
            language="he", task="transcribe", device="cpu",
            compute_type="int8", beam_size=1, vad_filter=True,
            condition_on_previous_text=False, batch_size=0,
            formats=["txt"],
        )
        patches, _ = _patch_worker()
        with patches["load_model"], patches["transcribe_faster"], \
             patches["transcribe_openai"], patches["preconvert_audio"], \
             patches["probe_duration_seconds"]:
            run_transcription_worker(app, opts)
        kinds = [e[0] for e in app.events]
        self.assertIn("failed", kinds)
        failed = [e for e in app.events if e[0] == "failed"][0]
        self.assertIn("Unknown backend", failed[1]["message"])


# ---------------------------------------------------------------------------
# Shared transcription helpers
# ---------------------------------------------------------------------------

class TestEmitProgress(unittest.TestCase):
    """Tests for _emit_progress helper."""

    def test_emits_current_progress_event(self):
        app = MockApp()
        p = Path("/fake/audio.wav")
        _emit_progress(app, p, "Transcribing", 42.5, 10.0, 5.0, 2.0, 20.0, 50.0)
        self.assertEqual(len(app.events), 1)
        kind, payload = app.events[0]
        self.assertEqual(kind, "current_progress")
        self.assertEqual(payload["path"], str(p))
        self.assertEqual(payload["phase"], "Transcribing")
        self.assertAlmostEqual(payload["percent"], 42.5)

    def test_none_eta_and_speed(self):
        app = MockApp()
        _emit_progress(app, Path("/f.wav"), "Init", 0, 0, None, None, 0, 100)
        payload = app.events[0][1]
        self.assertIsNone(payload["eta"])
        self.assertIsNone(payload["speed"])


class TestNormalizeSegment(unittest.TestCase):
    """Tests for _normalize_segment from both openai dicts and faster-whisper objects."""

    def test_a_punctuation_only_segment_carries_no_content(self):
        """The model occasionally emits a segment holding only
        punctuation; as a transcript paragraph or a subtitle cue it
        renders as debris, so it is dropped before any output."""
        assert not _segment_has_content("· -")
        assert not _segment_has_content(". . .")
        assert not _segment_has_content("")
        assert _segment_has_content("שלום.")
        assert _segment_has_content("ok")
        assert _segment_has_content("42")

    def test_from_dict(self):
        seg = {"id": 1, "start": 1.5, "end": 3.2, "text": "  hello  "}
        normed = _normalize_segment(seg, from_dict=True)
        self.assertEqual(normed["id"], 1)
        self.assertAlmostEqual(normed["start"], 1.5)
        self.assertAlmostEqual(normed["end"], 3.2)
        self.assertEqual(normed["text"], "hello")

    def test_from_dict_missing_fields(self):
        seg = {}
        normed = _normalize_segment(seg, from_dict=True)
        self.assertIsNone(normed["id"])
        self.assertAlmostEqual(normed["start"], 0.0)
        self.assertAlmostEqual(normed["end"], 0.0)
        self.assertEqual(normed["text"], "")

    def test_from_dict_none_text(self):
        seg = {"id": 0, "start": 0, "end": 1, "text": None}
        normed = _normalize_segment(seg, from_dict=True)
        self.assertEqual(normed["text"], "")

    def test_from_object(self):
        seg = types.SimpleNamespace(id=2, start=4.0, end=6.5, text="  world  ")
        normed = _normalize_segment(seg, from_dict=False)
        self.assertEqual(normed["id"], 2)
        self.assertAlmostEqual(normed["start"], 4.0)
        self.assertAlmostEqual(normed["end"], 6.5)
        self.assertEqual(normed["text"], "world")

    def test_from_object_no_id(self):
        seg = types.SimpleNamespace(start=0, end=1, text="ok")
        normed = _normalize_segment(seg, from_dict=False)
        self.assertIsNone(normed["id"])

    def test_from_object_none_text(self):
        seg = types.SimpleNamespace(id=0, start=0, end=1, text=None)
        normed = _normalize_segment(seg, from_dict=False)
        self.assertEqual(normed["text"], "")


class TestCompletionProgress(unittest.TestCase):
    """Tests for _completion_progress helper."""

    def test_emits_100_percent(self):
        app = MockApp()
        start = time.time() - 10.0
        _completion_progress(app, Path("/f.wav"), start, 30.0, 30.0)
        kind, payload = app.events[0]
        self.assertEqual(kind, "current_progress")
        self.assertEqual(payload["percent"], 100)
        self.assertEqual(payload["phase"], "transcribing_complete")
        self.assertGreater(payload["elapsed"], 0)

    def test_nothing_processed(self):
        app = MockApp()
        start = time.time()
        _completion_progress(app, Path("/f.wav"), start, 0, 0.0)
        payload = app.events[0][1]
        self.assertEqual(payload["percent"], 100)
        self.assertEqual(payload["processed_seconds"], 0)


# ---------------------------------------------------------------------------
# preconvert_audio paths
# ---------------------------------------------------------------------------

class TestPreconvertAudio(unittest.TestCase):
    """Tests for preconvert_audio: WAV passthrough, no-ffmpeg fallback, success."""

    def test_wav_returns_unchanged(self):
        p = Path("/some/file.wav")
        self.assertEqual(preconvert_audio(p), p)

    def test_wav_case_insensitive(self):
        p = Path("/some/file.WAV")
        self.assertEqual(preconvert_audio(p), p)

    @patch(f"{WORKER_MODULE}.ffmpeg_available", return_value=False)
    def test_no_ffmpeg_returns_source(self, _mock):
        p = Path("/some/file.mp3")
        self.assertEqual(preconvert_audio(p), p)

    @patch(f"{WORKER_MODULE}.ffmpeg_available", return_value=True)
    @patch(f"{WORKER_MODULE}.subprocess.run")
    def test_successful_conversion(self, mock_run, _mock_ff):
        with tempfile.TemporaryDirectory() as tmpdir:
            src = Path(tmpdir) / "test.mp3"
            src.write_bytes(b"\x00" * 50)
            # Make subprocess.run simulate a successful conversion
            def fake_run(cmd, **kw):
                out_path = Path(cmd[-1])
                out_path.write_bytes(b"RIFF" + b"\x00" * 50)
                return MagicMock(returncode=0)
            mock_run.side_effect = fake_run
            result = preconvert_audio(src)
            self.assertTrue(result.suffix == ".wav")
            self.assertNotEqual(result, src)

    @patch(f"{WORKER_MODULE}.ffmpeg_available", return_value=True)
    @patch(f"{WORKER_MODULE}.subprocess.run", side_effect=OSError("ffmpeg died"))
    def test_ffmpeg_crash_returns_source(self, _mock_run, _mock_ff):
        p = Path("/some/file.mp3")
        self.assertEqual(preconvert_audio(p), p)

    @patch(f"{WORKER_MODULE}.ffmpeg_available", return_value=False)
    def test_a_16k_pcm_wav_returns_unchanged(self, _mock_ff):
        with tempfile.TemporaryDirectory() as tmpdir:
            p = write_wav(Path(tmpdir) / "a.wav", rate=16000)
            self.assertEqual(preconvert_audio(p), p)

    @patch(f"{WORKER_MODULE}.ffmpeg_available", return_value=True)
    @patch(f"{WORKER_MODULE}.subprocess.run")
    def test_a_wav_at_another_rate_is_converted(self, mock_run, _mock_ff):
        with tempfile.TemporaryDirectory() as tmpdir:
            src = write_wav(Path(tmpdir) / "a.wav", rate=44100)

            def fake_run(cmd, **kw):
                Path(cmd[-1]).write_bytes(b"RIFF" + b"\x00" * 50)
                return MagicMock(returncode=0)
            mock_run.side_effect = fake_run
            result = preconvert_audio(src)
            self.assertNotEqual(result, src)
            self.assertEqual(result.suffix, ".wav")
            self.assertEqual(Path(mock_run.call_args[0][0][-1]).suffix, ".part")

    @patch(f"{WORKER_MODULE}.ffmpeg_available", return_value=False)
    def test_a_wav_at_another_rate_stays_without_ffmpeg(self, _mock_ff):
        with tempfile.TemporaryDirectory() as tmpdir:
            p = write_wav(Path(tmpdir) / "a.wav", rate=44100)
            self.assertEqual(preconvert_audio(p), p)


# ---------------------------------------------------------------------------
# _auto_batch_size branches
# ---------------------------------------------------------------------------

class TestAutoBatchSize(unittest.TestCase):
    """Tests for _auto_batch_size GPU memory thresholds."""

    def test_cpu_returns_1(self):
        self.assertEqual(_auto_batch_size("cpu"), 1)

    @patch(f"{WORKER_MODULE}.torch", create=True)
    def test_auto_without_torch_returns_1(self, mock_torch):
        """When device is 'auto' and torch import fails, fall back to cpu."""
        # Simulate torch import failure by making the function's import raise
        with patch.dict("sys.modules", {"torch": None}):
            result = _auto_batch_size("auto")
            self.assertEqual(result, 1)

    def _mock_torch(self, free_gb):
        """A torch stub reporting *free_gb* free on the device.

        The shared one, which raises on a field torch does not expose.
        """
        return fake_cuda_torch(free_gb)

    def test_cuda_high_memory_returns_16(self):
        with patch.dict("sys.modules", {"torch": self._mock_torch(8.0)}):
            self.assertEqual(_auto_batch_size("cuda"), 16)

    def test_cuda_medium_memory_returns_8(self):
        with patch.dict("sys.modules", {"torch": self._mock_torch(4.0)}):
            self.assertEqual(_auto_batch_size("cuda"), 8)

    def test_cuda_low_memory_returns_4(self):
        with patch.dict("sys.modules", {"torch": self._mock_torch(2.0)}):
            self.assertEqual(_auto_batch_size("cuda"), 4)

    def test_cuda_very_low_memory_returns_1(self):
        with patch.dict("sys.modules", {"torch": self._mock_torch(1.0)}):
            self.assertEqual(_auto_batch_size("cuda"), 1)


# ---------------------------------------------------------------------------
# _get_batched_pipeline fallback
# ---------------------------------------------------------------------------

class TestGetBatchedPipeline(unittest.TestCase):
    """Tests for _get_batched_pipeline caching and ImportError fallback."""

    def setUp(self):
        _batched_pipeline_cache.clear()

    def test_import_error_returns_model(self):
        """When faster_whisper.BatchedInferencePipeline is missing, return model."""
        model = MagicMock(name="fake_model")
        with patch.dict("sys.modules", {"faster_whisper": MagicMock(spec=[])}):
            result = _get_batched_pipeline(model)
        self.assertIs(result, model)

    def test_cache_hit(self):
        model = MagicMock(name="fake_model")
        sentinel = object()
        _batched_pipeline_cache[id(model)] = sentinel
        result = _get_batched_pipeline(model)
        self.assertIs(result, sentinel)

    def test_cache_stores_result(self):
        model = MagicMock(name="fake_model")
        _batched_pipeline_cache.clear()
        with patch.dict("sys.modules", {"faster_whisper": MagicMock(spec=[])}):
            _get_batched_pipeline(model)
        self.assertIn(id(model), _batched_pipeline_cache)


# ---------------------------------------------------------------------------
# Pause / resume mid-file
# ---------------------------------------------------------------------------

class TestPauseResume(unittest.TestCase):
    """Tests for pause/resume behavior during transcription."""

    def test_pause_then_resume_completes(self):
        """Simulate pause then resume — job finishes and emits pause/resume events."""
        with tempfile.TemporaryDirectory() as tmpdir:
            opts = _make_opts(tmpdir)
            audio = _make_fake_audio(tmpdir)
            app = MockApp(files=[audio])
            app.pause_event.clear()  # start paused

            # Unpause from a background thread before the worker starts
            def unpause():
                time.sleep(0.05)
                app.pause_event.set()
            threading.Thread(target=unpause, daemon=True).start()

            patches, _ = _patch_worker()
            with patches["load_model"], patches["transcribe_faster"], \
                 patches["transcribe_openai"], patches["preconvert_audio"], \
                 patches["probe_duration_seconds"], \
                 patches["validate_audio_file"]:
                run_transcription_worker(app, opts)
            kinds = [e[0] for e in app.events]
            self.assertIn("paused", kinds)
            self.assertIn("resumed", kinds)
            done_event = [e for e in app.events if e[0] == "done"][0]
            self.assertEqual(done_event[1]["done_count"], 1)

    def test_cancel_while_paused(self):
        """Cancel request during pause should result in cancelled done event."""
        with tempfile.TemporaryDirectory() as tmpdir:
            opts = _make_opts(tmpdir)
            audio = _make_fake_audio(tmpdir)
            app = MockApp(files=[audio])
            app.pause_event.clear()  # start paused

            # Cancel quickly from another thread so wait_if_paused exits
            def do_cancel():
                time.sleep(0.02)
                app.cancel_requested = True
            threading.Thread(target=do_cancel, daemon=True).start()

            patches, _ = _patch_worker()
            with patches["load_model"], patches["transcribe_faster"], \
                 patches["transcribe_openai"], patches["preconvert_audio"], \
                 patches["probe_duration_seconds"], \
                 patches["validate_audio_file"]:
                run_transcription_worker(app, opts)
            done_event = [e for e in app.events if e[0] == "done"][0]
            self.assertTrue(done_event[1]["cancelled"])


# ---------------------------------------------------------------------------
# Model corruption detection & recovery
# ---------------------------------------------------------------------------

class TestIsCt2CorruptionError(unittest.TestCase):
    """Tests for _is_ct2_corruption_error."""

    def test_matches_type_error_305(self):
        exc = RuntimeError(
            "[json.exception.type_error.305] cannot use operator[] "
            "with a string argument with null"
        )
        self.assertTrue(_is_ct2_corruption_error(exc))

    def test_matches_other_type_error_codes(self):
        exc = RuntimeError("[json.exception.type_error.302] type must be a number")
        self.assertTrue(_is_ct2_corruption_error(exc))

    def test_rejects_unrelated_runtime_error(self):
        exc = RuntimeError("CUDA out of memory")
        self.assertFalse(_is_ct2_corruption_error(exc))

    def test_rejects_non_runtime_error(self):
        exc = ValueError("[json.exception.type_error.305] wrong type")
        self.assertFalse(_is_ct2_corruption_error(exc))

    def test_matches_incomplete_model_bin(self):
        # Load-time error from ctranslate2 when model.bin is present but
        # shorter than its header claims. Verbatim wording from ct2 4.7.1.
        exc = RuntimeError(
            "File model.bin is incomplete: failed to read a buffer of "
            "size 39832320 at position 187"
        )
        self.assertTrue(_is_ct2_corruption_error(exc))

    def test_matches_unable_to_open_file(self):
        # Load-time error from ctranslate2 when model.bin is missing or its
        # binary format is incompatible with the installed ctranslate2 version.
        exc = RuntimeError(
            "Unable to open file 'model.bin' in model "
            "'C:\\Users\\testuser\\.cache\\huggingface\\hub\\"
            "models--ivrit-ai--whisper-large-v3-ct2\\snapshots\\abc123'"
        )
        self.assertTrue(_is_ct2_corruption_error(exc))


class TestModelBinStatus(unittest.TestCase):
    """Tests for _model_bin_status validation helper."""

    def test_ok_for_complete_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir)
            (d / "model.bin").write_bytes(b"x" * (11 * 1024 * 1024))
            (d / "config.json").write_text("{}", encoding="utf-8")
            (d / "tokenizer.json").write_text("{}", encoding="utf-8")
            ok, detail = _model_bin_status(d)
            self.assertTrue(ok, detail)
            self.assertIn("ok", detail)

    def test_fails_when_model_bin_missing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir)
            (d / "config.json").write_text("{}", encoding="utf-8")
            (d / "tokenizer.json").write_text("{}", encoding="utf-8")
            ok, detail = _model_bin_status(d)
            self.assertFalse(ok)
            self.assertIn("missing", detail)

    def test_fails_when_model_bin_too_small(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir)
            (d / "model.bin").write_bytes(b"tiny")
            (d / "config.json").write_text("{}", encoding="utf-8")
            (d / "tokenizer.json").write_text("{}", encoding="utf-8")
            ok, detail = _model_bin_status(d)
            self.assertFalse(ok)
            self.assertIn("too small", detail)


class TestDiscardShortModelBin(unittest.TestCase):
    """A truncated model.bin must be removed; a complete one never is."""

    def test_removes_short_model_bin(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir)
            (d / "model.bin").write_bytes(b"x" * 1024)
            self.assertTrue(_discard_short_model_bin(d))
            self.assertFalse((d / "model.bin").exists())

    def test_keeps_full_size_model_bin(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir)
            (d / "model.bin").write_bytes(b"x" * (_MIN_MODEL_BIN_BYTES + 1))
            self.assertFalse(_discard_short_model_bin(d))
            self.assertTrue((d / "model.bin").exists())

    def test_keeps_locked_model_bin(self):
        """A full-size file we cannot stat/unlink must survive."""
        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir)
            (d / "model.bin").write_bytes(b"x" * (_MIN_MODEL_BIN_BYTES + 1))
            with patch.object(Path, "unlink",
                              side_effect=PermissionError("locked")):
                self.assertFalse(_discard_short_model_bin(d))
            self.assertTrue((d / "model.bin").exists())

    def test_missing_model_bin_is_not_an_error(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            self.assertFalse(_discard_short_model_bin(Path(tmpdir)))

    @staticmethod
    def _hf_cache_layout(tmpdir, blob_size):
        """Build snapshots/<rev>/model.bin -> blobs/<etag>, as a real HF cache."""
        cache = Path(tmpdir)
        blobs = cache / "blobs"
        snapshot = cache / "snapshots" / "abc123"
        blobs.mkdir()
        snapshot.mkdir(parents=True)
        blob = blobs / "deadbeef"
        blob.write_bytes(b"x" * blob_size)
        (snapshot / "model.bin").symlink_to(blob)
        return snapshot, blob

    @unittest.skipUnless(SYMLINKS_AVAILABLE, NEEDS_SYMLINKS)
    def test_removes_the_blob_behind_a_hf_symlink(self):
        """Deleting only the link leaves the short blob, and huggingface_hub
        re-links it instead of downloading, so the retry transfers nothing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            snapshot, blob = self._hf_cache_layout(tmpdir, 1024)

            self.assertTrue(_discard_short_model_bin(snapshot))
            self.assertFalse((snapshot / "model.bin").is_symlink())
            self.assertFalse(blob.exists(),
                             "the blob holding the real bytes must go too")

    @unittest.skipUnless(SYMLINKS_AVAILABLE, NEEDS_SYMLINKS)
    def test_keeps_full_size_blob_behind_a_symlink(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            snapshot, blob = self._hf_cache_layout(
                tmpdir, _MIN_MODEL_BIN_BYTES + 1)

            self.assertFalse(_discard_short_model_bin(snapshot))
            self.assertTrue(blob.exists())
            self.assertTrue((snapshot / "model.bin").is_symlink())


class TestDownloadCacheCheck(unittest.TestCase):
    """An unfinished cache must resume, not raise and not count as done."""

    def test_incomplete_cache_resumes_download(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            incomplete = Path(tmpdir) / "incomplete"
            incomplete.mkdir()
            (incomplete / "config.json").write_text("{}", encoding="utf-8")
            (incomplete / "tokenizer.json").write_text("{}", encoding="utf-8")

            complete = Path(tmpdir) / "complete"
            complete.mkdir()
            (complete / "model.bin").write_bytes(b"x" * (11 * 1024 * 1024))
            (complete / "config.json").write_text("{}", encoding="utf-8")
            (complete / "tokenizer.json").write_text("{}", encoding="utf-8")

            calls = []

            def fake_snapshot(repo_id, local_files_only=False, **kwargs):
                calls.append(bool(local_files_only))
                if local_files_only:
                    return str(incomplete)
                return str(complete)

            host = MagicMock()
            fake_hub = types.ModuleType("huggingface_hub")
            fake_hub.snapshot_download = fake_snapshot
            with patch.dict("sys.modules", {"huggingface_hub": fake_hub}):
                result = _download_with_progress(host, "org/model")

            self.assertEqual(result, str(complete))
            self.assertEqual(calls, [True, False])
            messages = [
                c.kwargs.get("message", "")
                for c in host.post_event.call_args_list
                if c.args and c.args[0] == "log"
            ]
            self.assertTrue(any("incomplete" in m.lower() for m in messages))
            self.assertFalse(any("already cached" in m.lower() for m in messages))

    def test_truncated_model_bin_is_deleted_before_retry(self):
        """Without the delete, hub skips the existing file and fetches nothing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            snap = Path(tmpdir) / "snap"
            snap.mkdir()
            (snap / "model.bin").write_bytes(b"x" * 1024)   # truncated
            (snap / "config.json").write_text("{}", encoding="utf-8")
            (snap / "tokenizer.json").write_text("{}", encoding="utf-8")

            seen = []

            def fake_snapshot(repo_id, local_files_only=False, **kwargs):
                seen.append((snap / "model.bin").exists())
                if not local_files_only:
                    (snap / "model.bin").write_bytes(
                        b"x" * (11 * 1024 * 1024))
                return str(snap)

            host = MagicMock()
            fake_hub = types.ModuleType("huggingface_hub")
            fake_hub.snapshot_download = fake_snapshot
            with patch.dict("sys.modules", {"huggingface_hub": fake_hub}):
                result = _download_with_progress(host, "org/model")

            # First call sees the stub; the retry must see it gone.
            self.assertEqual(seen, [True, False])
            self.assertEqual(result, str(snap))
            ok, _ = _model_bin_status(Path(result))
            self.assertTrue(ok)

    def test_complete_cache_is_used(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            complete = Path(tmpdir) / "complete"
            complete.mkdir()
            (complete / "model.bin").write_bytes(b"x" * (11 * 1024 * 1024))
            (complete / "config.json").write_text("{}", encoding="utf-8")
            (complete / "tokenizer.json").write_text("{}", encoding="utf-8")

            calls = []

            def fake_snapshot(repo_id, local_files_only=False, **kwargs):
                calls.append(bool(local_files_only))
                return str(complete)

            host = MagicMock()
            fake_hub = types.ModuleType("huggingface_hub")
            fake_hub.snapshot_download = fake_snapshot
            with patch.dict("sys.modules", {"huggingface_hub": fake_hub}):
                result = _download_with_progress(host, "org/model")

            self.assertEqual(result, str(complete))
            self.assertEqual(calls, [True])
            messages = [
                c.kwargs.get("message", "")
                for c in host.post_event.call_args_list
                if c.args and c.args[0] == "log"
            ]
            self.assertTrue(any("already cached" in m.lower() for m in messages))


def _make_hf_cache(tmpdir, size=11 * 1024 * 1024, with_model_bin=True):
    """Build a minimal models--org--model/snapshots/<rev>/ tree."""
    cache = Path(tmpdir) / "models--org--model"
    snap = cache / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    if with_model_bin:
        (snap / "model.bin").write_bytes(b"x" * size)
    return cache, snap


def _deny_open(target, exc=None):
    """Return an `open` replacement that fails only for *target*.

    Note `OSError(13, ...)` auto-promotes to PermissionError via errno mapping,
    so a non-permission failure must use a different errno (EIO here).
    """
    real_open = open
    failure = exc if exc is not None else PermissionError(13, "Permission denied")

    def fake_open(file, *args, **kwargs):
        if Path(file) == Path(target):
            raise failure
        return real_open(file, *args, **kwargs)

    return fake_open


class TestLockedModelBin(unittest.TestCase):
    """A locked model.bin must be told apart from a corrupt one."""

    def test_none_when_readable(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache, _ = _make_hf_cache(tmpdir)
            self.assertIsNone(_locked_model_bin(cache))

    def test_none_when_no_snapshots_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = Path(tmpdir) / "models--org--model"
            cache.mkdir()
            self.assertIsNone(_locked_model_bin(cache))

    def test_none_when_model_bin_absent(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache, _ = _make_hf_cache(tmpdir, with_model_bin=False)
            self.assertIsNone(_locked_model_bin(cache))

    def test_returns_path_when_open_is_denied(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache, snap = _make_hf_cache(tmpdir)
            target = snap / "model.bin"
            with patch("builtins.open", _deny_open(target)):
                self.assertEqual(_locked_model_bin(cache), target)

    def test_other_oserror_is_not_treated_as_a_lock(self):
        """A non-permission failure must still fall through to the purge."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache, snap = _make_hf_cache(tmpdir)
            target = snap / "model.bin"
            io_error = OSError(5, "I/O error")   # EIO stays a plain OSError
            self.assertNotIsInstance(io_error, PermissionError)
            with patch("builtins.open", _deny_open(target, exc=io_error)):
                self.assertIsNone(_locked_model_bin(cache))


class TestPurgeAndReloadRespectsLocks(unittest.TestCase):
    """_purge_and_reload must never delete a cache that is merely locked."""

    def _opts(self):
        return RunOptions(
            backend="faster-whisper", model_spec="org/model", output_dir=".",
            language="he", task="transcribe", device="cpu",
            compute_type="int8", beam_size=1, vad_filter=False,
            condition_on_previous_text=False, batch_size=0, formats=["txt"],
        )

    def test_locked_cache_is_not_purged(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache, snap = _make_hf_cache(tmpdir)
            target = snap / "model.bin"
            host = MagicMock()
            with patch("builtins.open", _deny_open(target)), \
                 patch("hebrewscribe.core.worker._find_hf_cache_dir",
                       return_value=cache), \
                 patch("hebrewscribe.core.worker.shutil.rmtree") as rmtree, \
                 patch("hebrewscribe.core.worker.load_model") as fake_load:
                with self.assertRaises(RuntimeError) as ctx:
                    _purge_and_reload(host, self._opts())

            rmtree.assert_not_called()
            fake_load.assert_not_called()
            self.assertTrue(target.exists())

            # The message must explain and offer a way out, not just name the file.
            message = str(ctx.exception)
            self.assertIn("model.bin", message)
            self.assertIn("not allowed to open it", message)  # observation
            self.assertIn("left untouched", message)          # reassurance
            self.assertIn("delete", message)                  # way out
            self.assertIn(str(cache), message)                # what to delete

            # And the GUI must be told, at warning level.
            warnings = [
                c for c in host.post_event.call_args_list
                if c.args and c.args[0] == "log"
                and c.kwargs.get("level") == "warning"
            ]
            self.assertTrue(warnings, "no warning-level log event was posted")
            self.assertIn("nothing was deleted",
                          warnings[0].kwargs.get("message", "").lower())

    def test_flat_cache_without_snapshots_dir_is_still_protected(self):
        """A cache with model.bin directly under it must not be purged either."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = Path(tmpdir) / "models--org--model"
            cache.mkdir(parents=True)
            target = cache / "model.bin"
            target.write_bytes(b"x" * (11 * 1024 * 1024))
            host = MagicMock()
            with patch("builtins.open", _deny_open(target)), \
                 patch("hebrewscribe.core.worker._find_hf_cache_dir",
                       return_value=cache), \
                 patch("hebrewscribe.core.worker.shutil.rmtree") as rmtree, \
                 patch("hebrewscribe.core.worker.load_model") as fake_load:
                with self.assertRaises(RuntimeError):
                    _purge_and_reload(host, self._opts())

            rmtree.assert_not_called()
            fake_load.assert_not_called()
            self.assertTrue(target.exists())

    def test_readable_cache_is_still_purged(self):
        """The corrupt path must keep working — this is the regression guard."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache, _ = _make_hf_cache(tmpdir)
            host = MagicMock()
            with patch("hebrewscribe.core.worker._find_hf_cache_dir",
                       return_value=cache), \
                 patch("hebrewscribe.core.worker.shutil.rmtree") as rmtree, \
                 patch("hebrewscribe.core.worker.load_model",
                       return_value=("model", "cpu")) as fake_load:
                model, device = _purge_and_reload(host, self._opts())

            # Assert WHAT is deleted, not merely that a delete happened —
            # this is the most destructive line in the module.
            rmtree.assert_called_once()
            deleted = Path(rmtree.call_args.args[0])
            self.assertEqual(deleted, cache)
            self.assertEqual(deleted.name, "models--org--model")
            fake_load.assert_called_once()
            self.assertEqual((model, device), ("model", "cpu"))

    def test_lock_on_a_stale_revision_also_holds_off_the_purge(self):
        """Documented limit: the scan is not scoped to one revision."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache, _ = _make_hf_cache(tmpdir)
            stale = cache / "snapshots" / "old000"
            stale.mkdir(parents=True)
            stale_bin = stale / "model.bin"
            stale_bin.write_bytes(b"x" * (11 * 1024 * 1024))
            host = MagicMock()
            with patch("builtins.open", _deny_open(stale_bin)), \
                 patch("hebrewscribe.core.worker._find_hf_cache_dir",
                       return_value=cache), \
                 patch("hebrewscribe.core.worker.shutil.rmtree") as rmtree:
                with self.assertRaises(RuntimeError):
                    _purge_and_reload(host, self._opts())
            rmtree.assert_not_called()


class TestFindHfCacheDir(unittest.TestCase):
    """Tests for _find_hf_cache_dir."""

    def test_hub_id_found(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = Path(tmpdir) / "models--ivrit-ai--whisper-large-v3-ct2"
            cache_dir.mkdir()
            with patch("hebrewscribe.core.models.get_cache_dirs",
                       return_value=[Path(tmpdir)]):
                result = _find_hf_cache_dir("ivrit-ai/whisper-large-v3-ct2")
            self.assertEqual(result, cache_dir)

    def test_hub_id_not_found(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("hebrewscribe.core.models.get_cache_dirs",
                       return_value=[Path(tmpdir)]):
                result = _find_hf_cache_dir("ivrit-ai/whisper-large-v3-ct2")
            self.assertIsNone(result)

    def test_local_path_inside_hf_cache(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = (Path(tmpdir) / "models--org--name" /
                         "snapshots" / "abc123")
            model_dir.mkdir(parents=True)
            with patch("hebrewscribe.core.models.get_cache_dirs",
                       return_value=[Path(tmpdir)]):
                result = _find_hf_cache_dir(str(model_dir))
            self.assertIsNotNone(result)
            self.assertEqual(result.name, "models--org--name")

    def test_local_path_outside_hf_cache(self):
        result = _find_hf_cache_dir("/usr/local/models/my_model")
        self.assertIsNone(result)

    def test_models_prefix_outside_every_cache_root_is_refused(self):
        """A directory merely named models--* is not a cache to delete.

        The answer feeds shutil.rmtree, so a name match alone must never be
        enough — the directory has to belong to a known cache root.
        """
        with tempfile.TemporaryDirectory() as tmpdir, \
                tempfile.TemporaryDirectory() as cache_root:
            model_dir = Path(tmpdir) / "models--archive" / "my-model"
            model_dir.mkdir(parents=True)
            with patch("hebrewscribe.core.models.get_cache_dirs",
                       return_value=[Path(cache_root)]):
                result = _find_hf_cache_dir(str(model_dir))
            self.assertIsNone(result)

    def test_models_prefix_nested_below_a_cache_root_is_refused(self):
        """A cache lays repositories out as direct children of the root.

        Anything deeper carries the name without the layout, so it is treated
        as user-managed rather than as a repository this may remove.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            nested = Path(tmpdir) / "backups" / "models--org--name"
            nested.mkdir(parents=True)
            with patch("hebrewscribe.core.models.get_cache_dirs",
                       return_value=[Path(tmpdir)]):
                result = _find_hf_cache_dir(str(nested / "snapshots" / "abc"))
            self.assertIsNone(result)

    @unittest.skipUnless(SYMLINKS_AVAILABLE, NEEDS_SYMLINKS)
    def test_cache_root_reached_through_a_symlink_still_resolves(self):
        """A cache root reached through a symbolic link matches its own cache.

        Both the candidate and the root are resolved before being compared, so
        a relocated cache is still recognised as one.
        """
        with tempfile.TemporaryDirectory() as real_root, \
                tempfile.TemporaryDirectory() as link_parent:
            cache, snap = _make_hf_cache(real_root, with_model_bin=False)
            link_root = Path(link_parent) / "hub"
            link_root.symlink_to(real_root, target_is_directory=True)
            with patch("hebrewscribe.core.models.get_cache_dirs",
                       return_value=[link_root]):
                result = _find_hf_cache_dir(str(snap))
            self.assertEqual(result, cache)


class TestCachedModelDir(unittest.TestCase):
    """Only a directory inside a known cache root may be reported."""

    def test_reports_an_existing_cache_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = Path(tmpdir) / "models--ivrit-ai--whisper-large-v3-ct2"
            cache_dir.mkdir()
            with patch("hebrewscribe.core.models.get_cache_dirs",
                       return_value=[Path(tmpdir)]):
                self.assertEqual(
                    cached_model_dir("ivrit-ai/whisper-large-v3-ct2"),
                    cache_dir)

    def test_reports_nothing_when_the_model_is_absent(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("hebrewscribe.core.models.get_cache_dirs",
                       return_value=[Path(tmpdir)]):
                self.assertIsNone(
                    cached_model_dir("ivrit-ai/whisper-large-v3-ct2"))

    def test_reports_nothing_for_a_user_managed_directory(self):
        """A model the user placed themselves is never offered for removal."""
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir) / "my-hebrew-model"
            model_dir.mkdir()
            (model_dir / "model.bin").write_bytes(b"x")
            self.assertIsNone(cached_model_dir(str(model_dir)))


class TestDeleteCachedModel(unittest.TestCase):
    """Removal covers the whole repository directory and reports measured bytes."""

    @staticmethod
    def _cache(tmpdir, blob_size, link=False):
        """Build models--org--name/{blobs,snapshots/<rev>} as a real HF cache."""
        cache_dir = Path(tmpdir) / "models--ivrit-ai--whisper-large-v3-ct2"
        blobs = cache_dir / "blobs"
        snapshot = cache_dir / "snapshots" / "abc123"
        blobs.mkdir(parents=True)
        snapshot.mkdir(parents=True)
        blob = blobs / "deadbeef"
        blob.write_bytes(b"x" * blob_size)
        if link:
            (snapshot / "model.bin").symlink_to(blob)
        else:
            blob.rename(snapshot / "model.bin")
        return cache_dir, snapshot

    def test_removes_the_repository_directory_and_reports_bytes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir, _snapshot = self._cache(tmpdir, 4096)
            with patch("hebrewscribe.core.models.get_cache_dirs",
                       return_value=[Path(tmpdir)]):
                freed = delete_cached_model("ivrit-ai/whisper-large-v3-ct2")
            self.assertEqual(freed, 4096)
            self.assertFalse(cache_dir.exists())

    @unittest.skipUnless(SYMLINKS_AVAILABLE, NEEDS_SYMLINKS)
    def test_removes_the_blobs_a_snapshot_only_points_at(self):
        """The snapshot entry is a link; the bytes live in blobs/.

        Deleting the snapshot alone would free almost nothing wherever symlinks
        work, and everything on a Windows cache where the blob was moved in —
        the same file would pass on one machine and fail on the other. Removing
        the repository directory is the only target that covers both.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir, snapshot = self._cache(tmpdir, 8192, link=True)
            self.assertTrue((snapshot / "model.bin").is_symlink())
            with patch("hebrewscribe.core.models.get_cache_dirs",
                       return_value=[Path(tmpdir)]):
                freed = delete_cached_model("ivrit-ai/whisper-large-v3-ct2")
            self.assertEqual(freed, 8192)
            self.assertFalse(cache_dir.exists())

    def test_an_unmeasurable_directory_still_counts_as_removed(self):
        """Zero bytes, not None: the removal happened, only the size is unknown."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir, _snapshot = self._cache(tmpdir, 4096)
            with patch("hebrewscribe.core.models.get_cache_dirs",
                       return_value=[Path(tmpdir)]), \
                 patch("hebrewscribe.core.models.dir_size_bytes", return_value=None):
                freed = delete_cached_model("ivrit-ai/whisper-large-v3-ct2")
            self.assertEqual(freed, 0)
            self.assertFalse(cache_dir.exists())

    def test_reports_nothing_when_the_directory_survives(self):
        """A locked file is ordinary; the caller must not claim freed space."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir, _snapshot = self._cache(tmpdir, 4096)
            with patch("hebrewscribe.core.models.get_cache_dirs",
                       return_value=[Path(tmpdir)]), \
                 patch(f"{WORKER_MODULE}.shutil.rmtree"):
                freed = delete_cached_model("ivrit-ai/whisper-large-v3-ct2")
            self.assertIsNone(freed)
            self.assertTrue(cache_dir.exists())

    def test_reports_nothing_for_a_user_managed_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir) / "my-hebrew-model"
            model_dir.mkdir()
            (model_dir / "model.bin").write_bytes(b"x" * 4096)
            self.assertIsNone(delete_cached_model(str(model_dir)))
            self.assertTrue(model_dir.exists())


class TestModelCorruptionRecovery(unittest.TestCase):
    """Integration test: corrupt model triggers purge+reload+retry."""

    def test_recovery_succeeds_and_file_completes(self):
        """First transcribe raises CT2 corruption error, recovery succeeds,
        retry transcribes successfully."""
        with tempfile.TemporaryDirectory() as tmpdir:
            opts = _make_opts(tmpdir)
            audio = _make_fake_audio(tmpdir)
            app = MockApp(files=[audio])

            call_count = [0]

            def transcribe_fail_then_succeed(host, model, file_path, opts, **kwargs):
                call_count[0] += 1
                if call_count[0] == 1:
                    raise RuntimeError(
                        "[json.exception.type_error.305] cannot use operator[] "
                        "with a string argument with null"
                    )
                return as_result(_FAKE_RESULT)

            fresh_model = MagicMock(name="fresh_model")
            patches, mocks = _patch_worker(
                transcribe_faster=MagicMock(
                    side_effect=transcribe_fail_then_succeed),
            )

            # Mock _purge_and_reload to return a fresh model.
            with patches["load_model"], patches["transcribe_faster"], \
                 patches["transcribe_openai"], patches["preconvert_audio"], \
                 patches["probe_duration_seconds"], \
                 patches["validate_audio_file"], \
                 patch(f"{WORKER_MODULE}._purge_and_reload",
                       return_value=(fresh_model, "cpu")) as mock_purge:
                run_transcription_worker(app, opts)

            # Recovery was attempted.
            mock_purge.assert_called_once()
            # transcribe_faster was called twice (fail + retry).
            self.assertEqual(call_count[0], 2)
            # File completed successfully after retry.
            done_event = [e for e in app.events if e[0] == "done"][0]
            self.assertEqual(done_event[1]["done_count"], 1)
            self.assertEqual(done_event[1]["failed_count"], 0)
            # Log mentions recovery.
            log_msgs = [e[1]["message"] for e in app.events if e[0] == "log"]
            self.assertTrue(any("recovery" in m.lower() for m in log_msgs))

    def test_recovery_only_attempted_once_per_batch(self):
        """If recovery already happened and a second file hits the same error,
        it fails normally without a second purge."""
        with tempfile.TemporaryDirectory() as tmpdir:
            opts = _make_opts(tmpdir)
            files = [_make_fake_audio(tmpdir, f"f{i}.wav") for i in range(3)]
            app = MockApp(files=files)

            call_count = [0]

            def transcribe_fail_or_succeed(host, model, file_path, opts, **kwargs):
                call_count[0] += 1
                # Calls 1 (file1 fail) and 2 (file1 retry) and 3 (file2 fail)
                if call_count[0] in (1, 4):
                    raise RuntimeError(
                        "[json.exception.type_error.305] ...")
                return as_result(_FAKE_RESULT)

            fresh_model = MagicMock(name="fresh_model")
            patches, mocks = _patch_worker(
                transcribe_faster=MagicMock(
                    side_effect=transcribe_fail_or_succeed),
            )
            with patches["load_model"], patches["transcribe_faster"], \
                 patches["transcribe_openai"], patches["preconvert_audio"], \
                 patches["probe_duration_seconds"], \
                 patches["validate_audio_file"], \
                 patch(f"{WORKER_MODULE}._purge_and_reload",
                       return_value=(fresh_model, "cpu")) as mock_purge:
                run_transcription_worker(app, opts)

            # Recovery attempted only once (for file 1).
            self.assertEqual(mock_purge.call_count, 1)
            done_event = [e for e in app.events if e[0] == "done"][0]
            # file1: recovered, file2: succeeded, file3: failed (no second recovery)
            self.assertEqual(done_event[1]["done_count"], 2)
            self.assertEqual(done_event[1]["failed_count"], 1)

    def test_no_recovery_for_openai_backend(self):
        """CT2 corruption error with openai-whisper backend is not recoverable."""
        with tempfile.TemporaryDirectory() as tmpdir:
            opts = _make_opts(tmpdir, backend="openai-whisper")
            audio = _make_fake_audio(tmpdir)
            app = MockApp(files=[audio])

            patches, mocks = _patch_worker(
                transcribe_openai=MagicMock(side_effect=RuntimeError(
                    "[json.exception.type_error.305] ...")),
            )
            with patches["load_model"], patches["transcribe_faster"], \
                 patches["transcribe_openai"], patches["preconvert_audio"], \
                 patches["probe_duration_seconds"], \
                 patches["validate_audio_file"], \
                 patch(f"{WORKER_MODULE}._purge_and_reload") as mock_purge:
                run_transcription_worker(app, opts)

            mock_purge.assert_not_called()
            done_event = [e for e in app.events if e[0] == "done"][0]
            self.assertEqual(done_event[1]["failed_count"], 1)

    def test_recovery_failure_falls_through(self):
        """If _purge_and_reload itself fails, the file fails normally."""
        with tempfile.TemporaryDirectory() as tmpdir:
            opts = _make_opts(tmpdir)
            audio = _make_fake_audio(tmpdir)
            app = MockApp(files=[audio])

            patches, mocks = _patch_worker(
                transcribe_faster=MagicMock(side_effect=RuntimeError(
                    "[json.exception.type_error.305] ...")),
            )
            with patches["load_model"], patches["transcribe_faster"], \
                 patches["transcribe_openai"], patches["preconvert_audio"], \
                 patches["probe_duration_seconds"], \
                 patches["validate_audio_file"], \
                 patch(f"{WORKER_MODULE}._purge_and_reload",
                       side_effect=RuntimeError("Download failed")):
                run_transcription_worker(app, opts)

            done_event = [e for e in app.events if e[0] == "done"][0]
            self.assertEqual(done_event[1]["done_count"], 0)
            self.assertEqual(done_event[1]["failed_count"], 1)

    def test_recovery_at_load_time(self):
        """When load_model raises an 'Unable to open file' CT2 error, the worker
        purges the cache, reloads, and then transcribes successfully."""
        with tempfile.TemporaryDirectory() as tmpdir:
            opts = _make_opts(tmpdir)
            audio = _make_fake_audio(tmpdir)
            app = MockApp(files=[audio])

            fresh_model = MagicMock(name="fresh_model")
            corrupt_load_error = RuntimeError(
                "Unable to open file 'model.bin' in model '/some/cache/path'"
            )

            patches, mocks = _patch_worker()
            # load_model raises the CT2 load-time error on first call.
            patches["load_model"] = patch(
                f"{WORKER_MODULE}.load_model",
                side_effect=corrupt_load_error,
            )
            with patches["load_model"], patches["transcribe_faster"], \
                 patches["transcribe_openai"], patches["preconvert_audio"], \
                 patches["probe_duration_seconds"], \
                 patches["validate_audio_file"], \
                 patch(f"{WORKER_MODULE}._purge_and_reload",
                       return_value=(fresh_model, "cpu")) as mock_purge:
                run_transcription_worker(app, opts)

            # Recovery was triggered at load time.
            mock_purge.assert_called_once()
            # Transcription completed successfully after reload.
            done_event = [e for e in app.events if e[0] == "done"][0]
            self.assertEqual(done_event[1]["done_count"], 1)
            self.assertEqual(done_event[1]["failed_count"], 0)
            # Log mentions recovery.
            log_msgs = [e[1]["message"] for e in app.events if e[0] == "log"]
            self.assertTrue(any("recover" in m.lower() for m in log_msgs))

    def test_no_load_time_recovery_for_openai_backend(self):
        """CT2 load-time error with openai-whisper backend is not recoverable."""
        with tempfile.TemporaryDirectory() as tmpdir:
            opts = _make_opts(tmpdir, backend="openai-whisper")
            audio = _make_fake_audio(tmpdir)
            app = MockApp(files=[audio])

            patches, mocks = _patch_worker()
            patches["load_model"] = patch(
                f"{WORKER_MODULE}.load_model",
                side_effect=RuntimeError(
                    "Unable to open file 'model.bin' in model '/some/cache'"
                ),
            )
            with patches["load_model"], patches["transcribe_faster"], \
                 patches["transcribe_openai"], patches["preconvert_audio"], \
                 patches["probe_duration_seconds"], \
                 patches["validate_audio_file"], \
                 patch(f"{WORKER_MODULE}._purge_and_reload") as mock_purge:
                run_transcription_worker(app, opts)

            mock_purge.assert_not_called()
            # Worker posts "failed" (not "done") because the job never started.
            failed_events = [e for e in app.events if e[0] == "failed"]
            self.assertTrue(len(failed_events) > 0)


class TestDisplayPathInEvents(unittest.TestCase):
    """Progress/current_file events must carry the original source path even
    when the audio was pre-converted to a temp WAV — GUI rows are keyed by the
    original path, so a temp path would silently kill per-row progress."""

    def test_preconverted_events_use_original_path(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            opts = _make_opts(tmpdir)
            audio = _make_fake_audio(tmpdir, "song.mp3")
            temp_wav = Path(tmpdir) / "song_abc123.wav"
            temp_wav.write_bytes(b"RIFF" + b"\x00" * 50)

            seg = types.SimpleNamespace(id=0, start=0.0, end=1.0, text="hi")
            info = types.SimpleNamespace(duration=1.0, language="he",
                                         language_probability=1.0)
            model = MagicMock(name="fake_model")
            model.transcribe.return_value = (iter([seg]), info)

            app = MockApp(files=[audio])
            patches, mocks = _patch_worker(
                load_model=MagicMock(return_value=(model, "cpu")),
                preconvert_audio=MagicMock(return_value=temp_wav),
            )
            # transcribe_faster is deliberately NOT patched — the real one
            # must route display_path into its events.
            with patches["load_model"], patches["preconvert_audio"], \
                 patches["probe_duration_seconds"], \
                 patches["validate_audio_file"]:
                run_transcription_worker(app, opts)

            # The model was fed the temp WAV...
            model.transcribe.assert_called_once()
            self.assertEqual(model.transcribe.call_args[0][0], str(temp_wav))
            # ...but every event names the original file.
            prog_paths = {e[1]["path"] for e in app.events
                          if e[0] == "current_progress"}
            self.assertEqual(prog_paths, {audio})
            names = {e[1]["name"] for e in app.events if e[0] == "current_file"}
            self.assertIn("song.mp3", names)
            self.assertNotIn(temp_wav.name, names)


class TestPullBasedFileOrder(unittest.TestCase):
    """Verify that the pull-based worker processes files in next_file() order."""

    def test_files_processed_in_queue_order(self):
        """Worker processes files in the order next_file() returns them."""
        with tempfile.TemporaryDirectory() as tmpdir:
            opts = _make_opts(tmpdir)
            files = [_make_fake_audio(tmpdir, f"file{i}.wav") for i in range(4)]
            app = MockApp(files=files)
            patches, mocks = _patch_worker()
            with patches["load_model"], patches["transcribe_faster"], \
                 patches["transcribe_openai"], patches["preconvert_audio"], \
                 patches["probe_duration_seconds"], \
                 patches["validate_audio_file"]:
                run_transcription_worker(app, opts)

            # Extract the order files were started
            started_paths = [
                e[1]["path"] for e in app.events if e[0] == "file_started"
            ]
            self.assertEqual(started_paths, files)

    def test_reordered_queue_respected(self):
        """If next_file() returns files in a different order, worker follows."""
        with tempfile.TemporaryDirectory() as tmpdir:
            opts = _make_opts(tmpdir)
            files = [_make_fake_audio(tmpdir, f"file{i}.wav") for i in range(3)]
            # Reverse the order the mock returns files
            reordered = list(reversed(files))
            app = MockApp(files=reordered)
            patches, mocks = _patch_worker()
            with patches["load_model"], patches["transcribe_faster"], \
                 patches["transcribe_openai"], patches["preconvert_audio"], \
                 patches["probe_duration_seconds"], \
                 patches["validate_audio_file"]:
                run_transcription_worker(app, opts)

            started_paths = [
                e[1]["path"] for e in app.events if e[0] == "file_started"
            ]
            self.assertEqual(started_paths, reordered)

    def test_next_file_none_stops_worker(self):
        """Worker stops cleanly when next_file() returns None immediately."""
        with tempfile.TemporaryDirectory() as tmpdir:
            opts = _make_opts(tmpdir)
            app = MockApp(files=[])  # empty queue
            patches, mocks = _patch_worker()
            with patches["load_model"], patches["transcribe_faster"], \
                 patches["transcribe_openai"], patches["preconvert_audio"], \
                 patches["probe_duration_seconds"], \
                 patches["validate_audio_file"]:
                run_transcription_worker(app, opts)

            done_event = [e for e in app.events if e[0] == "done"][0]
            self.assertEqual(done_event[1]["done_count"], 0)
            self.assertEqual(done_event[1]["failed_count"], 0)
            self.assertFalse(done_event[1]["cancelled"])
            self.assertFalse(done_event[1]["stopped"])


class TestWorkerDiarization(unittest.TestCase):
    """Diarization integration: RunOptions, kwargs gating, flow, degrade paths."""

    def _diarize_patches(self, **overrides):
        """Patches on hebrewscribe.core.diarize used by the worker's lazy imports."""
        from types import SimpleNamespace
        turns = [{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"}]
        defaults = {
            "load_diarization_pipeline": MagicMock(return_value="fake-pipeline"),
            "load_waveform": MagicMock(
                return_value={"waveform": SimpleNamespace(), "sample_rate": 16000}),
            "diarize_waveform": MagicMock(return_value="fake-annotation"),
            "annotation_to_turns": MagicMock(return_value=turns),
        }
        defaults.update(overrides)
        return {name: patch(f"{DIARIZE_MODULE}.{name}", mock)
                for name, mock in defaults.items()}, defaults

    def _run(self, opts, app, dia_overrides=None, worker_overrides=None):
        patches, mocks = _patch_worker(**(worker_overrides or {}))
        dia_patches, dia_mocks = self._diarize_patches(**(dia_overrides or {}))
        with patches["load_model"], patches["transcribe_faster"], \
             patches["transcribe_openai"], patches["preconvert_audio"], \
             patches["probe_duration_seconds"], \
             patches["validate_audio_file"], \
             dia_patches["load_diarization_pipeline"], \
             dia_patches["load_waveform"], dia_patches["diarize_waveform"], \
             dia_patches["annotation_to_turns"]:
            run_transcription_worker(app, opts)
        return mocks, dia_mocks

    def test_runoptions_new_fields_default_off(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            opts = _make_opts(tmpdir)  # constructed without the new kwargs
            self.assertFalse(opts.diarize)
            self.assertEqual(opts.num_speakers, 0)
            self.assertEqual(opts.diarize_device, "auto")

    def test_validate_opts_rejects_negative_num_speakers(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            opts = _make_opts(tmpdir)
            opts.num_speakers = -1
            with self.assertRaises(ValueError):
                _validate_opts(opts)

    def test_normalize_segment_words_carried_and_absent(self):
        seg = types.SimpleNamespace(
            id=1, start=0.0, end=2.0, text="hi there",
            words=[types.SimpleNamespace(start=0.0, end=0.9, word="hi"),
                   types.SimpleNamespace(start=1.0, end=1.9, word=" there")])
        normed = _normalize_segment(seg)
        self.assertEqual(normed["words"], [
            {"start": 0.0, "end": 0.9, "word": "hi"},
            {"start": 1.0, "end": 1.9, "word": " there"}])
        seg_no_words = types.SimpleNamespace(id=1, start=0.0, end=2.0,
                                             text="hi", words=None)
        self.assertNotIn("words", _normalize_segment(seg_no_words))

    def test_transcribe_faster_word_timestamps_only_when_diarizing(self):
        from hebrewscribe.core.worker import transcribe_faster
        for diarize_on in (False, True):
            with tempfile.TemporaryDirectory() as tmpdir:
                opts = _make_opts(tmpdir)
                opts.batch_size = 1  # avoid the batched-pipeline path
                opts.diarize = diarize_on
                seen = {}

                def fake_transcribe(path, **kwargs):
                    seen.update(kwargs)
                    info = types.SimpleNamespace(
                        duration=1.0, language="he", language_probability=1.0)
                    return iter([]), info

                model = types.SimpleNamespace(transcribe=fake_transcribe)
                app = MockApp()
                transcribe_faster(app, model, Path(tmpdir) / "a.wav", opts)
                self.assertEqual("word_timestamps" in seen, diarize_on,
                                 f"diarize={diarize_on}: kwargs={sorted(seen)}")

    def test_diarize_happy_flow_labels_output(self):
        import json as json_mod
        with tempfile.TemporaryDirectory() as tmpdir:
            opts = _make_opts(tmpdir, formats=["txt", "srt", "json"])
            opts.diarize = True
            audio = _make_fake_audio(tmpdir, "hello.wav")
            app = MockApp(files=[audio])
            self._run(opts, app)
            txt = (Path(tmpdir) / "hello.txt").read_text(encoding="utf-8")
            self.assertEqual(txt, "דובר 1:\ntranscribed text\n")
            # srt/json must receive speakers through the REAL dispatcher —
            # guards the write_outputs speakers= passthrough for each writer.
            srt = (Path(tmpdir) / "hello.srt").read_text(encoding="utf-8")
            self.assertIn("דובר 1: transcribed text", srt)
            self.assertIn("-->", srt)
            data = json_mod.loads(
                (Path(tmpdir) / "hello.json").read_text(encoding="utf-8"))
            self.assertEqual(data["segments"][0]["speaker"], "SPEAKER_00")
            self.assertEqual(data["segments"][0]["speaker_label"], "דובר 1")
            self.assertEqual(data["meta"]["speakers"],
                             {"SPEAKER_00": "דובר 1"})
            phases = [p.get("phase") for k, p in app.events
                      if k == "current_file"]
            self.assertIn("identifying_speakers", phases)
            logs = [p["message"] for k, p in app.events if k == "log"]
            self.assertIn("Identified 1 speaker", logs)
            # Speaker identification precedes transcription, so the GUI is told
            # the speaker count while the preview pane is still empty.
            detected = [p for k, p in app.events if k == "speakers_detected"]
            self.assertEqual([p["count"] for p in detected], [1])
            kinds = [e[0] for e in app.events]
            self.assertLess(kinds.index("speakers_detected"),
                            kinds.index("file_finished"))
            done = [p for k, p in app.events if k == "done"][0]
            self.assertEqual(done["done_count"], 1)
            self.assertEqual(done["failed_count"], 0)

    def test_no_turns_keeps_plain_output(self):
        """Diarizer succeeds but finds no speech turns (music/silence):
        outputs must be identical to a plain transcript — no labels invented."""
        with tempfile.TemporaryDirectory() as tmpdir:
            opts = _make_opts(tmpdir, formats=["txt"])
            opts.diarize = True
            audio = _make_fake_audio(tmpdir, "hello.wav")
            app = MockApp(files=[audio])
            self._run(opts, app, dia_overrides={
                "annotation_to_turns": MagicMock(return_value=[])})
            txt = (Path(tmpdir) / "hello.txt").read_text(encoding="utf-8")
            self.assertEqual(txt, "transcribed text\n")
            logs = [p["message"] for k, p in app.events if k == "log"]
            self.assertIn("Identified 0 speakers", logs)
            # Nothing to label, so the count line is suppressed and the preview
            # streams plain text exactly as it would with diarization off.
            detected = [p for k, p in app.events if k == "speakers_detected"]
            self.assertEqual([p["count"] for p in detected], [0])
            done = [p for k, p in app.events if k == "done"][0]
            self.assertEqual(done["done_count"], 1)
            self.assertEqual(done["failed_count"], 0)

    def test_cancel_during_pipeline_load_cancels_run(self):
        """Cancel during the batch-start weights download must cancel the
        whole run (the DiarizationCancelled -> CancelledByUser conversion in
        the pipeline-load block), never degrade into a label-less batch."""
        from hebrewscribe.core.diarize import DiarizationCancelled
        with tempfile.TemporaryDirectory() as tmpdir:
            opts = _make_opts(tmpdir, formats=["txt"])
            opts.diarize = True
            audio = _make_fake_audio(tmpdir, "hello.wav")
            app = MockApp(files=[audio])
            _, dia_mocks = self._run(opts, app, dia_overrides={
                "load_diarization_pipeline": MagicMock(
                    side_effect=DiarizationCancelled())})
            done = [p for k, p in app.events if k == "done"][0]
            self.assertTrue(done["cancelled"])
            self.assertEqual(done["done_count"], 0)
            kinds = [e[0] for e in app.events]
            self.assertNotIn("file_finished", kinds)

    def test_pipeline_load_failure_degrades_batch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            opts = _make_opts(tmpdir, formats=["txt"])
            opts.diarize = True
            audio = _make_fake_audio(tmpdir, "hello.wav")
            app = MockApp(files=[audio])
            _, dia_mocks = self._run(opts, app, dia_overrides={
                "load_diarization_pipeline": MagicMock(
                    side_effect=RuntimeError("no weights"))})
            txt = (Path(tmpdir) / "hello.txt").read_text(encoding="utf-8")
            self.assertEqual(txt, "transcribed text\n")  # no labels
            warns = [p for k, p in app.events if k == "log"
                     and "without speaker labels" in p["message"]]
            self.assertTrue(warns)
            self.assertEqual(warns[0].get("level"), "warning")
            done = [p for k, p in app.events if k == "done"][0]
            self.assertEqual(done["done_count"], 1)
            # The per-file diarize path must never have run.
            dia_mocks["load_waveform"].assert_not_called()

    def test_per_file_diarize_failure_keeps_transcript(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            opts = _make_opts(tmpdir, formats=["txt"])
            opts.diarize = True
            audio = _make_fake_audio(tmpdir, "hello.wav")
            app = MockApp(files=[audio])
            self._run(opts, app, dia_overrides={
                "load_waveform": MagicMock(side_effect=MemoryError("oom"))})
            txt = (Path(tmpdir) / "hello.txt").read_text(encoding="utf-8")
            self.assertEqual(txt, "transcribed text\n")
            kinds = [e[0] for e in app.events]
            self.assertIn("file_finished", kinds)
            # The pass failed before producing turns, so nothing claims a
            # speaker count and no "Identified N speakers" line is written.
            self.assertNotIn("speakers_detected", kinds)
            self.assertFalse([p for k, p in app.events if k == "log"
                              and p["message"].startswith("Identified ")])
            warns = [p for k, p in app.events if k == "log"
                     and "keeping the transcript" in p["message"]]
            self.assertTrue(warns)
            self.assertEqual(warns[0].get("level"), "warning")
            done = [p for k, p in app.events if k == "done"][0]
            self.assertEqual(done["done_count"], 1)
            self.assertEqual(done["failed_count"], 0)

    def test_cancel_mid_diarize(self):
        from hebrewscribe.core.diarize import DiarizationCancelled
        with tempfile.TemporaryDirectory() as tmpdir:
            opts = _make_opts(tmpdir, formats=["txt"])
            opts.diarize = True
            audio = _make_fake_audio(tmpdir, "hello.wav")
            app = MockApp(files=[audio])
            self._run(opts, app, dia_overrides={
                "diarize_waveform": MagicMock(
                    side_effect=DiarizationCancelled())})
            done = [p for k, p in app.events if k == "done"][0]
            self.assertTrue(done["cancelled"])
            failed = [p for k, p in app.events if k == "file_failed"]
            self.assertEqual(failed[0]["status"], "cancelled")
            # Speaker identification leads, so a cancel there stops the file
            # before any transcription work or output happens.
            self.assertFalse(list(Path(tmpdir).glob("*.txt")))
            kinds = [e[0] for e in app.events]
            self.assertNotIn("preview", kinds)

    def test_retry_path_diarizes_too(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            opts = _make_opts(tmpdir, formats=["txt"])
            opts.diarize = True
            audio = _make_fake_audio(tmpdir, "hello.wav")
            app = MockApp(files=[audio])
            corrupt = RuntimeError(
                "[json.exception.type_error.305] cannot use operator[]")
            transcribe_mock = MagicMock(
                side_effect=[corrupt, as_result(_FAKE_RESULT)])
            with patch(f"{WORKER_MODULE}._purge_and_reload",
                       return_value=(MagicMock(), "cpu")):
                _, dia_mocks = self._run(
                    opts, app,
                    worker_overrides={"transcribe_faster": transcribe_mock})
            txt = (Path(tmpdir) / "hello.txt").read_text(encoding="utf-8")
            self.assertEqual(txt, "דובר 1:\ntranscribed text\n")
            # Diarization ran exactly once — on the successful retry.
            self.assertEqual(dia_mocks["load_waveform"].call_count, 1)
            done = [p for k, p in app.events if k == "done"][0]
            self.assertEqual(done["done_count"], 1)

    def test_long_file_ram_warning(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            opts = _make_opts(tmpdir, formats=["txt"])
            opts.diarize = True
            audio = _make_fake_audio(tmpdir, "long.wav")
            app = MockApp(files=[audio])
            self._run(opts, app, worker_overrides={
                "probe_duration_seconds": MagicMock(return_value=3 * 3600.0)})
            warns = [p for k, p in app.events if k == "log"
                     and "over 2 hours" in p["message"]]
            self.assertTrue(warns)
            self.assertEqual(warns[0].get("level"), "warning")
            done = [p for k, p in app.events if k == "done"][0]
            self.assertEqual(done["done_count"], 1)

    def test_diarize_progress_events_omit_audio_seconds(self):
        """Diarize-phase current_progress must not carry processed/total
        seconds (would double-count batch audio in the GUI's ETA)."""
        from hebrewscribe.core.diarize import diarize_waveform

        class _FakePipeline:
            def __call__(self, waveform, num_speakers=None, hook=None):
                hook("segmentation", None, total=10, completed=10)
                return types.SimpleNamespace(
                    exclusive_speaker_diarization="ann")

        app = MockApp()
        out = diarize_waveform(_FakePipeline(), {"waveform": None},
                               app, Path("/a/x.wav"), num_speakers=0,
                               total_seconds=100.0)
        self.assertEqual(out, "ann")
        prog = [p for k, p in app.events if k == "current_progress"]
        self.assertTrue(prog)
        self.assertNotIn("processed_seconds", prog[0])
        self.assertNotIn("total_seconds", prog[0])
        self.assertEqual(prog[0]["phase"], "identifying_speakers")

    def test_diarize_num_speakers_zero_maps_to_none(self):
        from hebrewscribe.core.diarize import diarize_waveform
        seen = {}

        class _FakePipeline:
            def __call__(self, waveform, num_speakers=None, hook=None):
                seen["num_speakers"] = num_speakers
                return "ann"

        app = MockApp()
        diarize_waveform(_FakePipeline(), {"waveform": None}, app,
                         Path("/a/x.wav"), num_speakers=0)
        self.assertIsNone(seen["num_speakers"])
        diarize_waveform(_FakePipeline(), {"waveform": None}, app,
                         Path("/a/x.wav"), num_speakers=3)
        self.assertEqual(seen["num_speakers"], 3)


class TestStreamedSpeakerPreview(unittest.TestCase):
    """The live preview labels segments from the turns as they stream.

    Labels are computed twice — once here for display, once by _apply_speakers
    for the output files. These tests pin the two renderings equal so they
    cannot drift apart.
    """

    TURNS = [{"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00"},
             {"start": 2.0, "end": 4.0, "speaker": "SPEAKER_01"}]

    def _segments(self):
        """Three segments: two from the first speaker, then one from the second."""
        return [
            types.SimpleNamespace(id=0, start=0.0, end=1.0, text="shalom",
                                  words=None),
            types.SimpleNamespace(id=1, start=1.0, end=2.0, text="ma nishma",
                                  words=None),
            types.SimpleNamespace(id=2, start=2.0, end=3.0, text="beseder",
                                  words=None),
        ]

    def _transcribe(self, opts, app, preview=None):
        from hebrewscribe.core.worker import transcribe_faster

        def fake_transcribe(path, **kwargs):
            info = types.SimpleNamespace(duration=4.0, language="he",
                                         language_probability=1.0)
            return iter(self._segments()), info

        model = types.SimpleNamespace(transcribe=fake_transcribe)
        with tempfile.TemporaryDirectory() as tmpdir:
            return transcribe_faster(app, model, Path(tmpdir) / "a.wav", opts,
                                     preview=preview)

    @staticmethod
    def _render(events):
        """Rebuild the .txt rendering from the preview events alone.

        The GUI lays a turn out one segment per line rather than joined by
        spaces, so this is not character-for-character what the pane shows —
        it proves the events carry everything the file rendering needs.
        """
        paragraphs = []
        for kind, p in events:
            if kind != "preview" or not p.get("text"):
                continue
            if p.get("new_turn", True):
                label = p.get("speaker_label")
                paragraphs.append(
                    [f"{label}:\n{p['text']}" if label else p["text"]])
            else:
                paragraphs[-1].append(p["text"])
        return "\n\n".join(" ".join(par) for par in paragraphs)

    def _run_labeled(self):
        from hebrewscribe.core.worker import _SpeakerPreview

        with tempfile.TemporaryDirectory() as tmpdir:
            opts = _make_opts(tmpdir)
            opts.batch_size = 1  # avoid the batched-pipeline path
            opts.diarize = True
            app = MockApp()
            preview = _SpeakerPreview(app, self.TURNS, opts)
            result = self._transcribe(opts, app, preview=preview)
            return opts, app, result

    def test_streamed_preview_matches_written_transcript(self):
        """The load-bearing guarantee: the preview events carry everything the
        .txt rendering needs, and rebuilding it from them alone reproduces what
        write_txt writes, character for character."""
        from hebrewscribe.core.outputs import format_speaker_transcript
        from hebrewscribe.core.worker import _apply_speakers

        opts, app, result = self._run_labeled()
        _apply_speakers(MockApp(), result, self.TURNS, opts)
        self.assertEqual(
            self._render(app.events),
            format_speaker_transcript(result.segments, result.speakers))

    def test_same_speaker_continues_the_paragraph(self):
        _, app, _ = self._run_labeled()
        previews = [p for k, p in app.events if k == "preview"]
        self.assertEqual([p["new_turn"] for p in previews],
                         [True, False, True])
        self.assertEqual([p["speaker_label"] for p in previews],
                         ["דובר 1", "דובר 1", "דובר 2"])

    def test_every_segment_advances_the_counter_once(self):
        _, app, _ = self._run_labeled()
        previews = [p for k, p in app.events if k == "preview"]
        self.assertEqual(sum(1 for p in previews if p["segment_advance"]), 3)

    def test_without_turns_preview_is_unlabeled(self):
        """Diarization off: the preview stream is byte-for-byte as before."""
        with tempfile.TemporaryDirectory() as tmpdir:
            opts = _make_opts(tmpdir)
            opts.batch_size = 1
            app = MockApp()
            self._transcribe(opts, app)
            previews = [p for k, p in app.events if k == "preview"]
            self.assertEqual([p["text"] for p in previews],
                             ["shalom", "ma nishma", "beseder"])
            self.assertTrue(all("speaker_label" not in p for p in previews))

    def test_worker_wires_the_preview_through_the_real_backend(self):
        """The whole run, with the real transcribe_faster: speaker turns from
        the pass that ran first must reach the streaming preview.

        This is where _process_one_file's wiring is asserted — the other flow
        tests patch transcribe_faster and cannot observe it.
        """
        from types import SimpleNamespace

        segments = self._segments()

        def fake_transcribe(path, **kwargs):
            info = types.SimpleNamespace(duration=4.0, language="he",
                                         language_probability=1.0)
            return iter(segments), info

        model = types.SimpleNamespace(transcribe=fake_transcribe)
        with tempfile.TemporaryDirectory() as tmpdir:
            opts = _make_opts(tmpdir, formats=["txt"])
            opts.batch_size = 1
            opts.diarize = True
            audio = _make_fake_audio(tmpdir, "hello.wav")
            app = MockApp(files=[audio])
            patches, _ = _patch_worker(
                load_model=MagicMock(return_value=(model, "cpu")))
            with patches["load_model"], patches["preconvert_audio"], \
                 patches["probe_duration_seconds"], \
                 patches["validate_audio_file"], \
                 patch(f"{DIARIZE_MODULE}.load_diarization_pipeline",
                       MagicMock(return_value="fake-pipeline")), \
                 patch(f"{DIARIZE_MODULE}.load_waveform",
                       MagicMock(return_value={"waveform": SimpleNamespace(),
                                               "sample_rate": 16000})), \
                 patch(f"{DIARIZE_MODULE}.diarize_waveform",
                       MagicMock(return_value="fake-annotation")), \
                 patch(f"{DIARIZE_MODULE}.annotation_to_turns",
                       MagicMock(return_value=self.TURNS)):
                run_transcription_worker(app, opts)

            previews = [p for k, p in app.events if k == "preview"]
            self.assertTrue(previews, "no preview events reached the GUI")
            self.assertEqual([p.get("speaker_label") for p in previews],
                             ["דובר 1", "דובר 1", "דובר 2"])
            # And the file on disk carries the same labels.
            txt = (Path(tmpdir) / "hello.txt").read_text(encoding="utf-8")
            self.assertEqual(txt.rstrip("\n"), self._render(app.events))

    def test_openai_tail_carries_whole_file_speaker_numbers(self):
        """That backend shows only the tail, but must not renumber it.

        openai-whisper returns everything at once, so the preview shows the
        last few segments. A speaker who only spoke earlier still holds their
        number, or the pane would call speaker 2 "speaker 1" while the .txt
        disagrees.
        """
        from hebrewscribe.core.worker import (_OPENAI_PREVIEW_SEGMENTS,
                                         _SpeakerPreview, transcribe_openai)

        # Two segments from the first speaker, then more than the preview
        # shows from the second — so the first never reaches the pane.
        tail = _OPENAI_PREVIEW_SEGMENTS
        raw = [{"id": 0, "start": 0.0, "end": 1.0, "text": "shalom"},
               {"id": 1, "start": 1.0, "end": 2.0, "text": "ma nishma"}]
        step = 2.0 / tail
        raw += [{"id": 2 + i, "start": 2.0 + i * step,
                 "end": 2.0 + (i + 1) * step, "text": f"beseder {i}"}
                for i in range(tail)]
        model = types.SimpleNamespace(
            transcribe=lambda path, **kwargs: {
                "segments": raw, "text": "…", "language": "he"})

        with tempfile.TemporaryDirectory() as tmpdir:
            opts = _make_opts(tmpdir)
            opts.backend = "openai-whisper"
            opts.diarize = True
            app = MockApp()
            with patch(f"{WORKER_MODULE}.probe_duration_seconds",
                       return_value=4.0):
                transcribe_openai(app, model, Path(tmpdir) / "a.wav", opts,
                                  "cpu",
                                  preview=_SpeakerPreview(app, self.TURNS,
                                                          opts))
            previews = [p for k, p in app.events if k == "preview"]
            self.assertEqual(len(previews), tail)
            self.assertEqual({p["speaker_label"] for p in previews},
                             {"דובר 2"})

    def test_the_first_shown_segment_opens_a_labelled_turn(self):
        """Priming numbers the speakers; it must not consume the first turn.

        A file whose closing stretch belongs to one speaker — a lecture, or any
        single-speaker recording — has the same speaker either side of the
        boundary between what is primed and what is shown. The first segment on
        screen still has to carry the label, or the pane reads as unlabelled
        text while the .txt for the same file is labelled.
        """
        from hebrewscribe.core.worker import _SpeakerPreview

        opts = types.SimpleNamespace(language="he", task="transcribe",
                                     diarize=True, num_speakers=0)
        turns = [{"start": 0.0, "end": 12.0, "speaker": "SPEAKER_00"}]
        segments = [{"start": float(i), "end": float(i + 1),
                     "text": f"line {i}", "speaker": "SPEAKER_00"}
                    for i in range(12)]

        app = MockApp()
        preview = _SpeakerPreview(app, turns, opts)
        preview.prime(segments[:4])
        self.assertEqual([k for k, _p in app.events], [],
                         "priming must show nothing")
        for segment in segments[4:]:
            preview.feed(segment)

        shown = [p for k, p in app.events if k == "preview"]
        self.assertTrue(shown)
        self.assertTrue(shown[0]["new_turn"])
        self.assertEqual(shown[0]["speaker_label"], "דובר 1")
        # The speaker never changes after that, so nothing else opens a turn.
        self.assertEqual([p["new_turn"] for p in shown[1:]],
                         [False] * (len(shown) - 1))

    def test_empty_segment_still_numbers_its_speaker(self):
        """build_speaker_map numbers a speaker's first appearance even on an
        empty segment, so the preview must too — otherwise the pane calls a
        speaker "דובר 1" while the file calls them "דובר 2"."""
        from hebrewscribe.core.diarize import (assign_speakers_to_segments,
                                          build_speaker_map)
        from hebrewscribe.core.worker import _SpeakerPreview

        # The first turn's speaker appears first, but says nothing.
        segments = [
            {"id": 0, "start": 0.0, "end": 1.0, "text": ""},
            {"id": 1, "start": 2.5, "end": 3.0, "text": "beseder"},
        ]
        assigned = assign_speakers_to_segments(segments, self.TURNS)
        expected = build_speaker_map(assigned, "he")
        spoken = next(s for s in assigned if (s.get("text") or "").strip())
        # The file calls the one speaker who talks "דובר 2".
        self.assertEqual(expected[spoken["speaker"]], "דובר 2")

        with tempfile.TemporaryDirectory() as tmpdir:
            opts = _make_opts(tmpdir)
            opts.diarize = True
            app = MockApp()
            preview = _SpeakerPreview(app, self.TURNS, opts)
            preview.set_language("he")
            for seg in segments:
                preview.feed(seg)

            labels = [p["speaker_label"] for k, p in app.events
                      if k == "preview"]
            self.assertEqual(labels, [expected[spoken["speaker"]]])

    def test_label_language_follows_the_detected_language(self):
        """A translate run produces English text and must not carry Hebrew
        labels, even though the audio language is Hebrew."""
        from hebrewscribe.core.worker import _SpeakerPreview

        with tempfile.TemporaryDirectory() as tmpdir:
            opts = _make_opts(tmpdir)
            opts.batch_size = 1
            opts.diarize = True
            opts.task = "translate"
            app = MockApp()
            self._transcribe(opts, app,
                             preview=_SpeakerPreview(app, self.TURNS, opts))
            labels = {p["speaker_label"] for k, p in app.events
                      if k == "preview"}
            self.assertEqual(labels, {"Speaker 1", "Speaker 2"})


class TestSelfTestDiarization(unittest.TestCase):
    """The optional speaker-identification self-test step."""

    def _run_selftest(self, dia_patches):
        from contextlib import ExitStack

        from hebrewscribe.core.worker import run_selftest
        with ExitStack() as stack:
            # The backend-import check must pass regardless of what this
            # environment has installed; these tests exercise the speaker
            # step only.
            stack.enter_context(patch.dict("sys.modules",
                                           {"faster_whisper": MagicMock()}))
            stack.enter_context(patch(f"{WORKER_MODULE}.load_model",
                                      return_value=(MagicMock(), "cpu")))
            stack.enter_context(patch(f"{WORKER_MODULE}.transcribe_faster",
                                      return_value=as_result(_FAKE_RESULT)))
            stack.enter_context(patch(f"{WORKER_MODULE}.ffmpeg_available",
                                      return_value=True))
            for p in dia_patches:
                stack.enter_context(p)
            return run_selftest(MockApp(), "faster-whisper", "cpu", "int8")

    def test_clean_skip_when_not_installed(self):
        result = self._run_selftest([
            patch("hebrewscribe.core.diarize.is_diarization_available",
                  return_value=False)])
        self.assertTrue(result.passed)
        self.assertTrue(any(c.code == "speakers_not_installed"
                            for c in result.checks))

    def test_warn_when_weights_missing(self):
        result = self._run_selftest([
            patch("hebrewscribe.core.diarize.is_diarization_available",
                  return_value=True),
            patch("hebrewscribe.core.diarize.resolve_weights_dir",
                  return_value=None)])
        self.assertTrue(result.passed)
        self.assertTrue(any(c.code == "speakers_download_pending"
                            for c in result.checks))

    def test_ok_when_weights_present_and_pipeline_loads(self):
        result = self._run_selftest([
            patch("hebrewscribe.core.diarize.is_diarization_available",
                  return_value=True),
            patch("hebrewscribe.core.diarize.resolve_weights_dir",
                  return_value=Path("/fake/weights")),
            patch("hebrewscribe.core.diarize.load_diarization_pipeline",
                  return_value=MagicMock())])
        self.assertTrue(result.passed)
        self.assertTrue(any(c.code == "speakers_ok" for c in result.checks))

    def test_fail_when_pipeline_broken(self):
        result = self._run_selftest([
            patch("hebrewscribe.core.diarize.is_diarization_available",
                  return_value=True),
            patch("hebrewscribe.core.diarize.resolve_weights_dir",
                  return_value=Path("/fake/weights")),
            patch("hebrewscribe.core.diarize.load_diarization_pipeline",
                  side_effect=RuntimeError("broken install"))])
        self.assertFalse(result.passed)
        self.assertTrue(any(c.code == "speakers_broken"
                            for c in result.checks))


class _PausedHost:
    def __init__(self):
        self.pause_event = threading.Event()
        self.pause_event.set()  # running (not paused)
        self.cancel_requested = True
        self.stop_requested = False
        self.events = []

    def post_event(self, kind, **payload):
        self.events.append(kind)


class TestTheWindowedRate(unittest.TestCase):
    """The streaming loop's speed follows the recent window, so a slow
    warm-up cannot freeze the countdown late in a long file."""

    def test_silent_until_the_window_has_enough(self):
        window = WindowedRate()
        window.add(0.0, 0.0)
        window.add(5.0, 10.0)
        self.assertIsNone(window.rate())

    def test_speaks_the_windows_own_pace(self):
        window = WindowedRate()
        window.add(0.0, 0.0)
        window.add(12.0, 30.0)
        self.assertAlmostEqual(window.rate(), 2.5)

    def test_follows_a_pace_change_instead_of_averaging_it_away(self):
        window = WindowedRate()
        # 60 s at 3.0x, then 60 s at 1.0x: the cumulative rate would say
        # 2.0x; the window says what the run is doing now.
        processed = 0.0
        for t in range(0, 61, 5):
            processed = t * 3.0
            window.add(float(t), processed)
        for t in range(65, 121, 5):
            processed += 5.0
            window.add(float(t), processed)
        self.assertAlmostEqual(window.rate(), 1.0, places=2)


class TestWaitIfPausedCancel(unittest.TestCase):
    def test_pending_cancel_wins_over_resume(self):
        """A cancel requested while paused must take effect on resume,
        not after the next file has already started."""
        from hebrewscribe.core.worker import wait_if_paused, CancelledByUser
        host = _PausedHost()
        with self.assertRaises(CancelledByUser):
            wait_if_paused(host)
        self.assertNotIn("resumed", host.events)

    def test_stop_while_paused_does_not_hang(self):
        """"Stop after current" pressed while paused must release the wait.

        Every caller breaks on stop_requested right after wait_if_paused
        returns, so swallowing the stop parks the run forever.
        """
        from hebrewscribe.core.worker import wait_if_paused
        host = _PausedHost()
        host.cancel_requested = False
        host.pause_event.clear()      # paused
        host.stop_requested = True    # ...and asked to stop

        done = threading.Event()
        t = threading.Thread(target=lambda: (wait_if_paused(host), done.set()),
                             daemon=True)
        t.start()
        self.assertTrue(done.wait(timeout=3),
                        "wait_if_paused hung on a paused+stop-requested host")


class TestValidateAudioFileGate(unittest.TestCase):
    """The decodability check runs ffprobe, so it gates on ffprobe.

    An installation may provide ffmpeg without ffprobe; the gate tests the
    binary it actually invokes.
    """

    def _validate(self, tmpdir):
        from hebrewscribe.core.worker import validate_audio_file
        path = Path(tmpdir) / "clip.mp3"
        path.write_bytes(b"x" * 4096)
        return validate_audio_file, path

    def test_the_probe_is_skipped_when_ffprobe_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            validate_audio_file, path = self._validate(tmp)
            with patch(f"{WORKER_MODULE}.ffprobe_available", return_value=False), \
                    patch(f"{WORKER_MODULE}.subprocess.run") as run:
                validate_audio_file(path)
            self.assertEqual(run.call_count, 0)

    def test_the_probe_runs_when_ffprobe_is_present(self):
        completed = types.SimpleNamespace(returncode=0, stdout="audio\n", stderr="")
        with tempfile.TemporaryDirectory() as tmp:
            validate_audio_file, path = self._validate(tmp)
            with patch(f"{WORKER_MODULE}.ffprobe_available", return_value=True), \
                    patch(f"{WORKER_MODULE}.subprocess.run",
                          return_value=completed) as run:
                validate_audio_file(path)
            self.assertEqual(run.call_count, 1)
            self.assertIn("ffprobe", run.call_args[0][0][0])

    def test_ffmpeg_alone_does_not_open_the_gate(self):
        """ffmpeg present, ffprobe absent."""
        with tempfile.TemporaryDirectory() as tmp:
            validate_audio_file, path = self._validate(tmp)
            with patch(f"{WORKER_MODULE}.ffmpeg_available", return_value=True), \
                    patch(f"{WORKER_MODULE}.ffprobe_available", return_value=False), \
                    patch(f"{WORKER_MODULE}.subprocess.run") as run:
                validate_audio_file(path)
            self.assertEqual(run.call_count, 0)

    def test_a_file_with_no_audio_stream_is_rejected(self):
        completed = types.SimpleNamespace(returncode=0, stdout="", stderr="")
        with tempfile.TemporaryDirectory() as tmp:
            validate_audio_file, path = self._validate(tmp)
            with patch(f"{WORKER_MODULE}.ffprobe_available", return_value=True), \
                    patch(f"{WORKER_MODULE}.subprocess.run", return_value=completed):
                with self.assertRaises(ValueError):
                    validate_audio_file(path)


if __name__ == "__main__":
    unittest.main()


class TestWordTimestampsFollowTheSpeakerTurns:
    """Word timestamps cost 10-30% CPU and are only needed to place speaker
    labels. Keyed to the option being ticked, a file whose speaker pass had
    already failed still paid for them and got nothing back."""

    @staticmethod
    def _opts(**kw):
        from hebrewscribe.core.worker import RunOptions
        base = dict(backend="faster-whisper", model_spec="m", output_dir=".",
                    language="he", task="transcribe", device="cpu",
                    compute_type="int8", beam_size=1, vad_filter=False,
                    condition_on_previous_text=False, batch_size=1,
                    formats=["txt"], diarize=True, num_speakers=0)
        base.update(kw)
        return RunOptions(**base)

    class _Model:
        def __init__(self, seen):
            self.seen = seen

        def transcribe(self, path, **kwargs):
            self.seen.update(kwargs)
            info = type("I", (), {"duration": 1.0, "language": "he",
                                  "language_probability": 1.0})()
            return iter([]), info

    def _run(self, host, **call_kw):
        from pathlib import Path
        from hebrewscribe.core.worker import transcribe_faster
        seen = {}
        transcribe_faster(host, self._Model(seen), Path("a.wav"),
                          self._opts(), **call_kw)
        return seen

    def test_turns_found_asks_for_word_timestamps(self):
        host = MockApp()
        assert self._run(host, word_timestamps=True).get("word_timestamps") is True

    def test_a_failed_speaker_pass_does_not(self):
        host = MockApp()
        assert "word_timestamps" not in self._run(host, word_timestamps=False)

    def test_the_option_alone_still_decides_when_nothing_is_passed(self):
        # The self-test calls transcribe_faster without the argument.
        host = MockApp()
        assert self._run(host).get("word_timestamps") is True


class TestTheSelfTestChecksTheRealOutputFolder(unittest.TestCase):
    """"Check this computer" answers for the folder the transcripts go to.

    The check wrote its test files to a scratch directory of its own, so the
    commonest reason a run produces nothing — a folder that cannot be written
    — was the one failure the check could not see.
    """

    def _run(self, output_dir):
        from contextlib import ExitStack

        from hebrewscribe.core.worker import run_selftest
        with ExitStack() as stack:
            stack.enter_context(patch.dict("sys.modules",
                                           {"faster_whisper": MagicMock()}))
            stack.enter_context(patch(f"{WORKER_MODULE}.load_model",
                                      return_value=(MagicMock(), "cpu")))
            stack.enter_context(patch(f"{WORKER_MODULE}.transcribe_faster",
                                      return_value=as_result(_FAKE_RESULT)))
            stack.enter_context(patch(f"{WORKER_MODULE}.ffmpeg_available",
                                      return_value=True))
            return run_selftest(MockApp(), "faster-whisper", "cpu", "int8",
                                output_dir=output_dir)

    @staticmethod
    def _writing_check(result):
        return next(c for c in result.checks if c.code.startswith("output"))

    def test_a_folder_that_can_be_written_passes(self):
        with tempfile.TemporaryDirectory() as good:
            result = self._run(good)
            self.assertEqual(self._writing_check(result).status, "ok")
            # Nothing of the check's own is left behind in the user's folder.
            self.assertEqual(list(Path(good).iterdir()), [])

    def test_a_folder_that_cannot_be_written_fails_and_names_itself(self):
        missing = str(Path(tempfile.gettempdir()) / "hs-no-such-folder-9f2a"
                      / "deeper")
        result = self._run(missing)
        check = self._writing_check(result)
        self.assertEqual(check.status, "fail")
        self.assertEqual(check.params["folder"], missing)
        self.assertFalse(result.passed)

    def test_with_no_folder_chosen_the_check_still_runs(self):
        result = self._run(None)
        self.assertEqual(self._writing_check(result).status, "ok")


def _transcribe(host, model, path, opts):
    from hebrewscribe.core.worker import transcribe_faster
    return transcribe_faster(host, model, path, opts)


class TestTheEngineIsHandedSamples(unittest.TestCase):
    """transcribe_faster gives faster-whisper the audio it can take without
    a decoder of its own: a 16 kHz PCM WAV arrives as float32 samples, and
    only a file in some other shape arrives as a path."""

    class _Model:
        def __init__(self):
            self.audio = None

        def transcribe(self, audio, **kwargs):
            self.audio = audio
            info = types.SimpleNamespace(duration=1.0, language="he",
                                         language_probability=1.0)
            return iter([]), info

    def _opts(self, tmpdir):
        return RunOptions(
            backend="faster-whisper", model_spec="m", output_dir=tmpdir,
            language="he", task="transcribe", device="cpu",
            compute_type="int8", beam_size=1, vad_filter=False,
            condition_on_previous_text=False, batch_size=1, formats=["txt"])

    def test_a_16k_wav_arrives_as_samples(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as tmpdir:
            p = write_wav(Path(tmpdir) / "a.wav", rate=16000, seconds=1)
            model = self._Model()
            _transcribe(MockApp(), model, p, self._opts(tmpdir))
            self.assertIsInstance(model.audio, np.ndarray)
            self.assertEqual(len(model.audio), 16000)
            self.assertEqual(str(model.audio.dtype), "float32")

    def test_any_other_file_arrives_as_its_path(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "a.wav"
            p.write_bytes(b"RIFF" + b"\x00" * 50)
            model = self._Model()
            with patch(f"{WORKER_MODULE}.probe_duration_seconds",
                       return_value=1.0):
                _transcribe(MockApp(), model, p, self._opts(tmpdir))
            self.assertEqual(model.audio, str(p))


class TestOneOwnerForTheOfflineCacheLookup(unittest.TestCase):
    """Asking the hub whether a model is cached must happen in one place.

    A second copy of the lookup is how a caller ends up going online for a
    model that is already on disk: the copy is written without the offline
    flag, or keeps it and drifts on the pattern list. The rule is checked
    over the source because a behavioural test passes just as happily with
    two lookups that currently agree.
    """

    def test_local_files_only_appears_in_one_module(self):
        package = Path(__file__).parent.parent.parent / "hebrewscribe"
        owners = sorted(
            path.relative_to(package).as_posix()
            for path in package.rglob("*.py")
            if "local_files_only" in path.read_text(encoding="utf-8")
        )
        self.assertEqual(owners, ["core/worker.py"], owners)
