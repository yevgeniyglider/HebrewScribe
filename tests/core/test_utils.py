"""Smoke tests for utility functions and output writers."""

import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from hebrewscribe.core.utils import (
    format_timestamp, format_hms, safe_stem, unique_stem,
    load_json, save_json, AUDIO_EXTENSIONS, plural, shorten,
    ffprobe_available, probe_duration_seconds, get_log_dir, download_percent,
    setup_logging,
    run_command, read_wave_file,
)
from hebrewscribe.core import utils as utils_mod
from tests.helpers import write_wav
from hebrewscribe.core.outputs import write_txt, write_srt


class TestPlural(unittest.TestCase):
    """Guards the singular/plural boundary and the zero case."""

    def test_singular_has_no_suffix(self):
        self.assertEqual(plural(1, "file"), "1 file")

    def test_plural_and_zero_take_the_suffix(self):
        self.assertEqual(plural(2, "file"), "2 files")
        self.assertEqual(plural(0, "file"), "0 files")

    def test_explicit_suffix(self):
        self.assertEqual(plural(1, "entry", "s"), "1 entry")
        self.assertEqual(plural(3, "box", "es"), "3 boxes")


class TestAudioExtensions(unittest.TestCase):
    def test_entries_are_normalized(self):
        # The set is compared against Path.suffix.lower() everywhere.
        for ext in AUDIO_EXTENSIONS:
            self.assertTrue(ext.startswith("."), ext)
            self.assertEqual(ext, ext.lower(), ext)

    def test_common_video_containers_supported(self):
        # Video files are valid input (audio extracted via ffmpeg); a user's
        # .mov/.avi must appear in the file dialog and survive drag-and-drop.
        for ext in (".mp4", ".mkv", ".webm", ".mpeg",
                    ".mov", ".avi", ".wmv", ".mpg", ".m4v", ".3gp", ".flv"):
            self.assertIn(ext, AUDIO_EXTENSIONS)


class TestFormatTimestamp(unittest.TestCase):
    def test_zero(self):
        self.assertEqual(format_timestamp(0.0), "00:00:00,000")

    def test_normal(self):
        self.assertEqual(format_timestamp(3661.5), "01:01:01,500")

    def test_none_treated_as_zero(self):
        self.assertEqual(format_timestamp(None), "00:00:00,000")

    def test_sub_second(self):
        self.assertEqual(format_timestamp(0.001), "00:00:00,001")

    def test_large_value(self):
        result = format_timestamp(36000.0)
        self.assertEqual(result, "10:00:00,000")


class TestFormatHms(unittest.TestCase):
    def test_none(self):
        self.assertEqual(format_hms(None), "--:--")

    def test_negative(self):
        self.assertEqual(format_hms(-1), "--:--")

    def test_zero(self):
        self.assertEqual(format_hms(0), "00:00")

    def test_minutes_only(self):
        self.assertEqual(format_hms(125), "02:05")

    def test_with_hours(self):
        self.assertEqual(format_hms(3661), "01:01:01")


class TestSafeStem(unittest.TestCase):
    def test_normal(self):
        self.assertEqual(safe_stem(Path("/foo/bar.mp3")), "bar")

    def test_empty_stem(self):
        self.assertEqual(safe_stem(Path("/foo/.mp3")), "transcript")

    def test_whitespace_stem(self):
        self.assertEqual(safe_stem(Path("/foo/  .mp3")), "transcript")


class TestUniqueStem(unittest.TestCase):
    def test_no_collision(self):
        used = set()
        result = unique_stem(Path("/a/b/file.mp3"), Path("/out"), ["txt"], used)
        self.assertEqual(result, "file")
        self.assertIn("file", used)

    def test_collision_with_used_stems(self):
        used = {"file"}
        result = unique_stem(Path("/a/b/file.mp3"), Path("/out"), ["txt"], used)
        self.assertEqual(result, "file_b")

    def test_collision_with_existing_file(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            (out / "file.txt").write_text("x")
            used = set()
            result = unique_stem(Path("/a/b/file.mp3"), out, ["txt"], used)
            self.assertEqual(result, "file_b")

    def test_double_collision(self):
        used = {"file", "file_b"}
        result = unique_stem(Path("/a/b/file.mp3"), Path("/out"), ["txt"], used)
        self.assertEqual(result, "file_b_2")


class TestLoadSaveJson(unittest.TestCase):
    def test_roundtrip(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "test.json"
            data = {"key": "value", "num": 42}
            save_json(p, data)
            loaded = load_json(p, {})
            self.assertEqual(loaded, data)

    def test_load_missing_returns_default(self):
        result = load_json(Path("/nonexistent/path.json"), {"default": True})
        self.assertEqual(result, {"default": True})

    def test_load_corrupt_returns_default(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "bad.json"
            p.write_text("not json{{{", encoding="utf-8")
            result = load_json(p, "fallback")
            self.assertEqual(result, "fallback")

    def test_load_corrupt_backs_up_original(self):
        """A corrupt file is renamed aside, not left to be overwritten."""
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "bad.json"
            p.write_text("not json{{{", encoding="utf-8")
            load_json(p, {})
            backup = Path(tmpdir) / "bad.json.corrupt.bak"
            self.assertFalse(p.exists())
            self.assertTrue(backup.exists())
            self.assertEqual(backup.read_text(encoding="utf-8"), "not json{{{")

    def test_save_leaves_no_temp_file(self):
        """Atomic save: the .tmp intermediate must not survive."""
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "out.json"
            save_json(p, {"a": 1})
            self.assertEqual(load_json(p, {}), {"a": 1})
            self.assertEqual(sorted(f.name for f in Path(tmpdir).iterdir()),
                             ["out.json"])


class TestWriteTxt(unittest.TestCase):
    def test_writes_text(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "out.txt"
            write_txt(p, "  hello world  ")
            self.assertEqual(p.read_text(encoding="utf-8"), "hello world\n")


class TestWriteSrt(unittest.TestCase):
    def test_writes_valid_srt(self):
        import tempfile
        segments = [
            {"start": 0.0, "end": 1.5, "text": "Hello"},
            {"start": 1.5, "end": 3.0, "text": "World"},
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "out.srt"
            write_srt(p, segments)
            content = p.read_text(encoding="utf-8")
            self.assertIn("1\n00:00:00,000 --> 00:00:01,500\nHello", content)
            self.assertIn("2\n00:00:01,500 --> 00:00:03,000\nWorld", content)


def test_resilient_rotation_survives_oserror(tmp_path, monkeypatch):
    """Log rotation must survive a locked log file (second app instance):
    the handler reopens its stream instead of silently going dark."""
    import logging
    import logging.handlers
    from hebrewscribe.core.utils import _ResilientRotatingFileHandler

    log_file = tmp_path / "test.log"
    handler = _ResilientRotatingFileHandler(str(log_file), maxBytes=50,
                                            backupCount=2, encoding="utf-8")

    def failing_rollover(self):
        # Mimic the stock behaviour on Windows: stream closed, then the
        # rename fails because another process holds the file open.
        if self.stream:
            self.stream.close()
            self.stream = None
        raise OSError(32, "The process cannot access the file")

    monkeypatch.setattr(logging.handlers.RotatingFileHandler,
                        "doRollover", failing_rollover)

    handler.doRollover()  # must not raise
    assert handler.stream is not None and not handler.stream.closed

    record = logging.LogRecord("t", logging.INFO, __file__, 1,
                               "still logging", None, None)
    handler.emit(record)
    handler.close()
    assert "still logging" in log_file.read_text(encoding="utf-8")


class TestShorten(unittest.TestCase):
    """A truncated message must be distinguishable from a complete one."""

    def test_short_text_is_untouched(self):
        self.assertEqual(shorten("Model failed to load", 60),
                         "Model failed to load")

    def test_text_exactly_at_the_limit_is_untouched(self):
        self.assertEqual(shorten("abcde", 5), "abcde")

    def test_surrounding_whitespace_is_stripped(self):
        self.assertEqual(shorten("  padded  ", 60), "padded")

    def test_cut_text_ends_on_a_word_boundary_with_an_ellipsis(self):
        result = shorten("the quick brown fox jumps over the lazy dog", 20)
        self.assertTrue(result.endswith("…"))
        self.assertLessEqual(len(result), 20)
        # Never mid-word: the last kept word is whole.
        self.assertFalse(result[:-1].rstrip().endswith("jum"))
        self.assertEqual(result, "the quick brown fox…")

    def test_result_never_exceeds_the_limit(self):
        for limit in range(1, 40):
            with self.subTest(limit=limit):
                self.assertLessEqual(
                    len(shorten("a message that is comfortably too long", limit)),
                    limit)

    def test_a_single_overlong_word_is_cut_rather_than_dropped(self):
        # Falling back to the last space would leave nothing at all here.
        result = shorten("Traceback:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", 12)
        self.assertEqual(len(result), 12)
        self.assertTrue(result.endswith("…"))
        self.assertTrue(result.startswith("Traceback"))

    def test_non_positive_limit_yields_empty(self):
        self.assertEqual(shorten("anything", 0), "")
        self.assertEqual(shorten("anything", -5), "")


class _Completed:
    def __init__(self, returncode=0, stdout=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = ""


class _Stop(Exception):
    """Stands in for whatever a caller raises to stop a running command."""


class TestRunCommand(unittest.TestCase):
    """Converting a multi-hour recording outlasts anyone's patience.

    The caller is given a say while the command runs, so Cancel lands in a
    fraction of a second rather than when ffmpeg happens to finish.
    """

    _SLEEPER = [sys.executable, "-c", "import time; time.sleep(30)"]

    def test_what_the_poll_raises_ends_the_command(self):
        polls = []

        def on_poll():
            polls.append(1)
            if len(polls) > 1:
                raise _Stop()

        children = []
        real_popen = subprocess.Popen

        def spy(*args, **kwargs):
            child = real_popen(*args, **kwargs)
            children.append(child)
            return child

        started = time.monotonic()
        with patch("hebrewscribe.core.utils.subprocess.Popen", spy):
            with self.assertRaises(_Stop):
                run_command(self._SLEEPER, timeout=600, on_poll=on_poll)
        self.assertLess(time.monotonic() - started, 10,
                        "the command outlived the request to stop it")
        self.assertEqual(len(children), 1)
        self.assertIsNotNone(children[0].poll(),
                             "the command was left running")

    def test_a_caller_that_is_already_finished_starts_nothing(self):
        def refuse(*args, **kwargs):
            raise AssertionError("the command was started after the stop")

        def on_poll():
            raise _Stop()

        with patch("hebrewscribe.core.utils.subprocess.Popen", refuse):
            with self.assertRaises(_Stop):
                run_command(self._SLEEPER, timeout=600, on_poll=on_poll)

    def test_the_exit_code_and_output_come_back_whole(self):
        script = ("import sys; sys.stdout.write('out'); "
                  "sys.stderr.write('why'); sys.exit(2)")
        completed = run_command([sys.executable, "-c", script], timeout=30,
                                on_poll=lambda: None,
                                stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True)
        self.assertEqual(completed.returncode, 2)
        self.assertEqual(completed.stdout, "out")
        self.assertEqual(completed.stderr, "why")

    def test_a_command_that_prints_steadily_does_not_stall(self):
        # ffmpeg reports its progress the whole way through a conversion; the
        # pipe it writes to is a few tens of kilobytes and must keep draining.
        script = ("import sys\n"
                  "for _ in range(20000):\n"
                  "    sys.stderr.write('x' * 100 + '\\n')")
        completed = run_command([sys.executable, "-c", script], timeout=60,
                                on_poll=lambda: None,
                                stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True)
        self.assertEqual(completed.returncode, 0)
        self.assertEqual(len(completed.stderr), 20000 * 101)

    def test_the_timeout_still_applies(self):
        with self.assertRaises(subprocess.TimeoutExpired):
            run_command(self._SLEEPER, timeout=1, on_poll=lambda: None)

    def test_without_a_poll_it_is_a_plain_run(self):
        with patch("hebrewscribe.core.utils.subprocess.run",
                   return_value=_Completed(0)) as run:
            run_command(["ffprobe"], timeout=5)
        self.assertEqual(run.call_count, 1)
        self.assertEqual(run.call_args[1]["timeout"], 5)


class TestFfprobeAvailable(unittest.TestCase):
    """validate_audio_file gates on this, so it must ask for ffprobe itself."""

    def test_asks_for_ffprobe_not_ffmpeg(self):
        with patch("hebrewscribe.core.utils.subprocess.run",
                   return_value=_Completed(0)) as run:
            self.assertTrue(ffprobe_available())
        argv = run.call_args[0][0]
        self.assertIn("ffprobe", argv[0])
        self.assertNotIn("ffmpeg", Path(argv[0]).name)

    def test_non_zero_exit_is_unavailable(self):
        with patch("hebrewscribe.core.utils.subprocess.run",
                   return_value=_Completed(1)):
            self.assertFalse(ffprobe_available())

    def test_missing_binary_is_unavailable(self):
        with patch("hebrewscribe.core.utils.subprocess.run",
                   side_effect=FileNotFoundError):
            self.assertFalse(ffprobe_available())


class TestProbeDurationSeconds(unittest.TestCase):
    """Audio duration, not container duration.

    A screen recording can hold 12 s of video over 3 s of audio; the callers
    budget transcription work, which is bounded by the audio.
    """

    def test_prefers_the_audio_stream_over_the_container(self):
        with patch("hebrewscribe.core.utils.subprocess.run",
                   return_value=_Completed(0, "3.0\naudio\n12.0\n")):
            self.assertAlmostEqual(probe_duration_seconds(Path("clip.mov")), 3.0)

    def test_falls_back_to_the_container_when_the_stream_says_na(self):
        with patch("hebrewscribe.core.utils.subprocess.run",
                   return_value=_Completed(0, "N/A\naudio\n12.0\n")):
            self.assertAlmostEqual(probe_duration_seconds(Path("clip.mkv")), 12.0)

    def test_falls_back_to_the_container_when_there_is_no_stream_line(self):
        with patch("hebrewscribe.core.utils.subprocess.run",
                   return_value=_Completed(0, "N/A\naudio\n42.5\n")):
            self.assertAlmostEqual(probe_duration_seconds(Path("a.mp3")), 42.5)

    def test_a_file_with_no_audio_stream_has_no_length(self):
        """A silent screen recording carries nothing to transcribe. The
        container answers for its video track, so taking that answer put a
        file in the queue reading like ordinary speech."""
        with patch("hebrewscribe.core.utils.subprocess.run",
                   return_value=_Completed(0, "8.0\n")):
            self.assertIsNone(probe_duration_seconds(Path("silent.mp4")))

    def test_zero_and_negative_values_are_skipped(self):
        with patch("hebrewscribe.core.utils.subprocess.run",
                   return_value=_Completed(0, "0.0\naudio\n8.0\n")):
            self.assertAlmostEqual(probe_duration_seconds(Path("a.mp4")), 8.0)

    def test_asks_for_both_durations_in_one_call(self):
        # One call per file: the queue probes each file as it is added.
        with patch("hebrewscribe.core.utils.subprocess.run",
                   return_value=_Completed(0, "3.0\naudio\n12.0\n")) as run:
            probe_duration_seconds(Path("clip.mov"))
        self.assertEqual(run.call_count, 1)
        argv = run.call_args[0][0]
        self.assertIn("stream=duration,codec_type:format=duration", argv)
        self.assertIn("a:0", argv)

    def test_wav_fallback_when_ffprobe_is_unusable(self):
        import wave
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "tone.wav"
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(8000)
                wf.writeframes(b"\x00\x00" * 16000)  # 2.0 s
            with patch("hebrewscribe.core.utils.subprocess.run",
                       side_effect=FileNotFoundError):
                self.assertAlmostEqual(probe_duration_seconds(wav_path), 2.0)

    def test_returns_none_when_nothing_can_read_it(self):
        with patch("hebrewscribe.core.utils.subprocess.run",
                   return_value=_Completed(1, "")):
            self.assertIsNone(probe_duration_seconds(Path("broken.mp3")))


@unittest.skipIf(sys.platform == "win32",
                 "POSIX modes are not honoured on Windows")
class TestLogDirIsPrivate(unittest.TestCase):
    """The log names the files that were transcribed, so it stays private."""

    def test_a_new_log_directory_is_owner_only(self):
        with tempfile.TemporaryDirectory() as home:
            with patch("hebrewscribe.core.utils.Path.home", return_value=Path(home)):
                log_dir = get_log_dir()
            self.assertEqual(log_dir.stat().st_mode & 0o777, 0o700)

    def test_the_parent_directory_is_left_alone(self):
        """~/.hebrewscribe also holds the model cache, and is left as it is."""
        with tempfile.TemporaryDirectory() as home:
            parent = Path(home) / ".hebrewscribe"
            parent.mkdir()
            parent.chmod(0o755)
            with patch("hebrewscribe.core.utils.Path.home", return_value=Path(home)):
                get_log_dir()
            self.assertEqual(parent.stat().st_mode & 0o777, 0o755)

    def test_an_existing_world_readable_directory_is_tightened(self):
        """mkdir(exist_ok=True) leaves the mode alone, so it is set after."""
        with tempfile.TemporaryDirectory() as home:
            existing = Path(home) / ".hebrewscribe" / "logs"
            existing.mkdir(parents=True)
            existing.chmod(0o755)
            with patch("hebrewscribe.core.utils.Path.home", return_value=Path(home)):
                log_dir = get_log_dir()
            self.assertEqual(log_dir.stat().st_mode & 0o777, 0o700)

    def test_a_directory_that_refuses_the_mode_is_still_returned(self):
        """Logging must not fail because permissions could not be set."""
        with tempfile.TemporaryDirectory() as home:
            with patch("hebrewscribe.core.utils.Path.home", return_value=Path(home)), \
                    patch("hebrewscribe.core.utils.Path.chmod",
                          side_effect=OSError("read-only")):
                log_dir = get_log_dir()
            self.assertTrue(log_dir.is_dir())


class TestDownloadPercent(unittest.TestCase):
    """One computation behind both progress readouts.

    It has to answer for the cases where no honest figure exists, and for a
    transfer that reports more bytes than the total it was given.
    """

    def test_an_ordinary_transfer(self):
        self.assertEqual(download_percent(25, 100), 25.0)

    def test_a_zero_total_has_no_percentage(self):
        self.assertIsNone(download_percent(25, 0))

    def test_a_missing_total_has_no_percentage(self):
        self.assertIsNone(download_percent(25, None))

    def test_a_total_that_is_not_a_number_has_no_percentage(self):
        self.assertIsNone(download_percent(25, "unknown"))

    def test_nothing_downloaded_yet_reads_as_zero(self):
        self.assertEqual(download_percent(None, 100), 0.0)

    def test_a_transfer_that_overshoots_stops_at_100(self):
        """A resumed transfer can report more bytes than the total it was
        given."""
        self.assertEqual(download_percent(150, 100), 100.0)

    def test_a_negative_amount_stops_at_zero(self):
        self.assertEqual(download_percent(-5, 100), 0.0)


class TestNullStreams(unittest.TestCase):
    """A window-only launch has no console, and libraries still write to one.

    ``pythonw.exe``, a double-clicked ``.pyw`` and an application bundle built
    without a console all leave ``sys.stdout`` and ``sys.stderr`` set to None.
    """

    def setUp(self):
        self._saved = (sys.stdout, sys.stderr)
        self.addCleanup(self._restore)

    def _restore(self):
        sys.stdout, sys.stderr = self._saved

    def test_a_missing_console_is_given_the_null_device(self):
        sys.stdout = None
        sys.stderr = None
        utils_mod._install_null_streams()
        self.assertIsNotNone(sys.stdout)
        self.assertIsNotNone(sys.stderr)
        sys.stderr.write("a progress bar draws into nothing\n")
        sys.stderr.flush()

    def test_a_console_that_exists_is_left_alone(self):
        marker = self._saved[0]
        sys.stdout = marker
        sys.stderr = marker
        utils_mod._install_null_streams()
        self.assertIs(sys.stdout, marker)
        self.assertIs(sys.stderr, marker)

    def test_logging_setup_provides_the_streams_first(self):
        """The console handler is built from sys.stderr, so the stream has to
        exist before it."""
        called = []
        with patch.object(utils_mod, "_install_null_streams",
                          lambda: called.append(True)):
            setup_logging()
        self.assertEqual(called, [True])


class TestSelfTestAudioPath(unittest.TestCase):

    def test_resolves_from_source(self):
        """The self-test clip must resolve relative to the repository root,
        wherever this module sits inside the package."""
        p = utils_mod._selftest_audio_path()
        self.assertIsNotNone(p, "self-test audio clip not found from source")
        self.assertTrue(p.exists())
        self.assertEqual(p.name, "speech_6s.wav")


if __name__ == "__main__":
    unittest.main()


class TestReadWaveFile(unittest.TestCase):
    """read_wave_file hands back 16 kHz samples and refuses any other rate
    before it decodes a frame."""

    def test_the_wrong_rate_is_refused_before_the_frames_are_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write_wav(Path(tmp) / "a.wav", rate=44100, seconds=1)
            read = []
            real_open = utils_mod.wave.open

            class _Spy:
                def __init__(self, wf):
                    self._wf = wf

                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    self._wf.close()

                def __getattr__(self, name):
                    if name == "readframes":
                        read.append(True)
                    return getattr(self._wf, name)

            utils_mod.wave.open = lambda *a, **k: _Spy(real_open(*a, **k))
            try:
                with self.assertRaises(ValueError):
                    read_wave_file(p)
            finally:
                utils_mod.wave.open = real_open
            self.assertEqual(read, [], "the frames were decoded before the rate was checked")

    def test_the_right_rate_is_read_as_float32_mono(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write_wav(Path(tmp) / "b.wav", rate=16000, channels=2, seconds=1)
            arr, rate = read_wave_file(p)
            self.assertEqual(rate, 16000)
            self.assertEqual(len(arr), 16000)
            self.assertEqual(str(arr.dtype), "float32")
