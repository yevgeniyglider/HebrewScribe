"""Regression tests for the paper-cut fixes.

Each test pins one fixed behaviour, grouped by the module the behaviour
lives in.
"""

import contextlib
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from hebrewscribe.core.utils import unique_stem
from hebrewscribe.core.models import get_cache_dirs
from hebrewscribe.ui.app import TranscriberApp
import hebrewscribe.ui.icons
from hebrewscribe.ui.icons import _SCALES
from tests.helpers import MockApp, fake_cuda_torch
from tests.core.test_recorder import _make_recorder
from tests.core.test_worker import _make_fake_audio, _make_opts, _patch_worker


class _TempDirCase(unittest.TestCase):
    """Base for tests that need a throwaway directory."""

    def _dir(self) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return Path(tmp.name)


class TestOverwriteOutputs(_TempDirCase):
    """`unique_stem` replaces earlier files only when asked to."""

    def test_without_overwrite_an_existing_file_forces_a_new_stem(self):
        out = self._dir()
        (out / "interview.txt").write_text("old", encoding="utf-8")
        stem = unique_stem(Path("/audio/interview.mp3"), out, ["txt"], set())
        self.assertNotEqual(stem, "interview")

    def test_with_overwrite_the_existing_file_is_reused(self):
        out = self._dir()
        (out / "interview.txt").write_text("old", encoding="utf-8")
        stem = unique_stem(Path("/audio/interview.mp3"), out, ["txt"], set(),
                           overwrite=True)
        self.assertEqual(stem, "interview")

    def test_overwrite_still_separates_two_files_in_one_batch(self):
        # Replacing last run's output is opt-in; one batch item quietly
        # destroying another's is never wanted.
        out = self._dir()
        used = set()
        first = unique_stem(Path("/a/interview.mp3"), out, ["txt"], used,
                            overwrite=True)
        second = unique_stem(Path("/b/interview.mp3"), out, ["txt"], used,
                             overwrite=True)
        self.assertNotEqual(first, second)


class TestCacheDirs(unittest.TestCase):
    """huggingface_hub derives its cache from XDG_CACHE_HOME when set."""

    def test_xdg_cache_home_is_searched(self):
        with patch.dict(os.environ, {"XDG_CACHE_HOME": "/xdg-cache"},
                        clear=False):
            for name in ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
                os.environ.pop(name, None)
            roots = [str(p) for p in get_cache_dirs()]
        self.assertIn(str(Path("/xdg-cache") / "huggingface" / "hub"), roots)

    def test_absent_xdg_adds_nothing(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("XDG_CACHE_HOME", None)
            roots = [str(p) for p in get_cache_dirs()]
        self.assertFalse(any("xdg" in r.lower() for r in roots))


class TestIconScales(unittest.TestCase):
    """125% is the common Windows scale and needs its own entry."""

    def test_a_125_percent_display_has_an_exact_match(self):
        scales = [value for value, _suffix in _SCALES]
        self.assertIn(1.25, scales)

    def test_no_two_scales_are_equidistant_from_a_common_setting(self):
        # An exact tie would be decided by rounding noise in the reported
        # DPI, so two identical machines could draw different icon sizes.
        for setting in (1.0, 1.25, 1.5, 2.0, 3.0):
            distances = sorted(abs(setting - value) for value, _ in _SCALES)
            self.assertLess(distances[0], distances[1],
                            f"{setting} has no single nearest scale")


class TestPreconvertCleanup(_TempDirCase):
    """Converted WAVs are discarded once their source is finished with."""

    def test_discard_removes_the_converted_copy(self):
        from hebrewscribe.core import worker
        tmpdir = self._dir()
        source = Path("/audio/lecture.mp3")
        with patch.object(worker, "_PRECONVERT_DIR", str(tmpdir)):
            converted = tmpdir / worker._preconvert_name(source)
            converted.write_bytes(b"RIFF")
            worker.discard_preconverted(source)
            self.assertFalse(converted.exists())

    def test_discard_leaves_a_wav_source_alone(self):
        # A .wav source is never converted; its path IS the input file.
        from hebrewscribe.core import worker
        tmpdir = self._dir()
        source = tmpdir / "already.wav"
        source.write_bytes(b"RIFF")
        with patch.object(worker, "_PRECONVERT_DIR", str(tmpdir)):
            worker.discard_preconverted(source)
        self.assertTrue(source.exists())

    def test_a_missing_converted_file_is_not_an_error(self):
        from hebrewscribe.core import worker
        tmpdir = self._dir()
        with patch.object(worker, "_PRECONVERT_DIR", str(tmpdir)):
            worker.discard_preconverted(Path("/audio/never-converted.mp3"))


class TestBatchLoopDiscardsConvertedFiles(_TempDirCase):
    """The batch loop must actually call the cleanup, not just own it.

    Both halves were covered separately — the helper by its own tests and the
    loop by the flow tests — while the one line joining them was asserted
    nowhere.
    """

    def _run(self, names, **overrides):
        """Run a batch over *names*, recording what got discarded."""
        from unittest.mock import MagicMock
        from hebrewscribe.core import worker
        out_dir = self._dir()
        files = []
        for name in names:
            files.append(_make_fake_audio(str(out_dir), name))
        discarded = []
        patches, _mocks = _patch_worker(
            discard_preconverted=MagicMock(side_effect=discarded.append),
            **overrides)
        app = MockApp(files=files)
        with contextlib.ExitStack() as stack:
            for patcher in patches.values():
                stack.enter_context(patcher)
            worker.run_transcription_worker(
                app, _make_opts(str(out_dir)))
        return discarded

    def test_every_finished_file_is_discarded(self):
        discarded = self._run(["one.mp3", "two.mp3"])
        self.assertEqual([p.name for p in discarded], ["one.mp3", "two.mp3"])

    def test_a_failed_file_is_discarded_too(self):
        from unittest.mock import MagicMock
        discarded = self._run(
            ["broken.mp3"],
            transcribe_faster=MagicMock(side_effect=RuntimeError("boom")))
        self.assertEqual([p.name for p in discarded], ["broken.mp3"])


class TestRecorderReleasesTheLockOnAFailedStart(unittest.TestCase):
    """A dictation session that dies during start-up must say it stopped.

    Only rec_stopped lowers the GUI's recording lock, and that lock disables
    the batch Start button. Without it, an experimental feature failing
    disables the main one until the user presses Stop on nothing.
    """

    def test_a_failed_model_load_reports_stopped(self):
        events = []
        rec = _make_recorder(lambda kind, **p: events.append((kind, p)))
        rec._recording = True
        with patch.object(rec, "_load_transcription_model",
                          side_effect=RuntimeError("no model")):
            rec._transcribe_thread_func()
        kinds = [k for k, _ in events]
        self.assertIn("rec_error", kinds)
        self.assertIn("rec_stopped", kinds)
        # The error has to arrive first: the GUI keeps an error-coloured
        # status when rec_stopped lands, and replaces any other.
        self.assertLess(kinds.index("rec_error"), kinds.index("rec_stopped"))
        self.assertFalse(rec.is_recording())

    def test_a_successful_session_does_not_report_stopped_early(self):
        events = []
        rec = _make_recorder(lambda kind, **p: events.append((kind, p)))
        rec._recording = True
        rec._transcribe_queue.put(None)
        with patch.object(rec, "_load_transcription_model", lambda: None):
            rec._transcribe_thread_func()
        # stop() owns rec_stopped on the normal path.
        self.assertNotIn("rec_stopped", [k for k, _ in events])
        self.assertTrue(rec.is_recording())


class TestRecorderLeavesSpeechModeOnForceFlush(unittest.TestCase):
    """The 30-second flush resets the VAD, so it must reset speech state too.

    Silero only reports "end" for a run it reported "start" for. Staying in
    speech mode across the reset means a speaker who stops right there is
    never noticed, and silence is transcribed every 30 seconds until Stop.
    """

    class _FakeVadIterator:
        """Reports one speech start, then nothing — like Silero after a reset.

        The real iterator only ever reports "end" for a run it reported
        "start" for, which is the property the fix depends on.
        """

        def __init__(self):
            self.started = False
            self.resets = 0

        def __call__(self, chunk, return_seconds=False):
            if not self.started:
                self.started = True
                return {"start": 0}
            return None

        def reset_states(self):
            self.resets += 1
            self.started = True  # a reset does not re-arm a new "start"

    @staticmethod
    def _vad_torch():
        """The VAD loop needs only torch.from_numpy(...).float()."""
        torch = types.ModuleType("torch")
        torch.from_numpy = lambda arr: types.SimpleNamespace(
            float=lambda: arr)
        return torch

    def test_silence_after_a_force_flush_is_not_transcribed_again(self):
        import numpy as np
        from hebrewscribe.core import recorder
        from hebrewscribe.core.recorder import (
            LiveRecorder, CHUNK_SAMPLES, MAX_SPEECH_SECONDS, SAMPLE_RATE)

        rec = LiveRecorder(event_callback=lambda kind, **p: None, language="he",
                           model_spec="tiny", device="cpu", compute_type="int8")
        rec._vad_iterator = self._FakeVadIterator()

        # Enough chunks for two force-flushes, so a recorder that never leaves
        # speech mode queues a second, silent segment.
        per_flush = int(MAX_SPEECH_SECONDS * SAMPLE_RATE) // CHUNK_SAMPLES + 2
        chunk = np.zeros(CHUNK_SAMPLES, dtype=np.float32)
        for _ in range(per_flush * 2):
            rec._audio_queue.put(chunk)
        rec._audio_queue.put(None)

        vad = rec._vad_iterator
        with patch.dict(sys.modules, {"torch": self._vad_torch()}), \
             patch.object(rec, "_load_vad", lambda: setattr(rec, "_vad_iterator", vad)), \
             patch.object(rec, "_start_audio_stream", lambda: None), \
             patch.object(rec, "_close_stream", lambda: None):
            rec._vad_thread_func()

        queued = []
        while not rec._transcribe_queue.empty():
            queued.append(rec._transcribe_queue.get_nowait())
        segments = [q for q in queued if q is not None]
        self.assertEqual(len(segments), 1,
                         "only the first 30 seconds were speech; the rest is "
                         "silence the VAD never re-triggered on")


class _ElapsedHarness:
    """Carries only the state the elapsed-time helpers read."""

    def __init__(self):
        from tests.helpers import install_session
        install_session(self)
        self._file_wall_starts = {}
        self._file_paused_starts = {}


class TestPausedTimeIsNotCountedAsWork(unittest.TestCase):
    """Speed and ETA divide work by elapsed time.

    A pause that counts as processing time makes every figure wrong for the
    rest of the run — and it never recovers, because the inflated wall clock
    is the denominator of both.
    """

    def _harness(self):
        from hebrewscribe.ui.app import TranscriberApp
        h = _ElapsedHarness()
        h._paused_now = TranscriberApp._paused_now.__get__(h)
        h._elapsed = TranscriberApp._elapsed.__get__(h)
        h._file_elapsed = TranscriberApp._file_elapsed.__get__(h)
        return h

    def test_a_finished_pause_is_subtracted(self):
        h = self._harness()
        start = time.time() - 100.0
        h._session._paused_total = 40.0
        self.assertAlmostEqual(h._elapsed(start), 60.0, delta=1.0)

    def test_a_pause_in_progress_is_subtracted_too(self):
        h = self._harness()
        start = time.time() - 100.0
        h._session._pause_started_at = time.time() - 30.0
        self.assertAlmostEqual(h._elapsed(start), 70.0, delta=1.0)

    def test_elapsed_never_goes_negative(self):
        h = self._harness()
        h._session._paused_total = 500.0
        self.assertEqual(h._elapsed(time.time() - 10.0), 0.0)

    def test_an_unstarted_clock_reads_zero(self):
        self.assertEqual(self._harness()._elapsed(0.0), 0.0)

    def test_a_pause_before_a_file_started_is_not_charged_to_it(self):
        h = self._harness()
        h._session._paused_total = 40.0            # all of it before this file began
        h._file_wall_starts["a.wav"] = time.time() - 20.0
        h._file_paused_starts["a.wav"] = 40.0
        self.assertAlmostEqual(h._file_elapsed("a.wav"), 20.0, delta=1.0)

    def test_a_pause_during_a_file_is_charged_to_it(self):
        h = self._harness()
        h._file_wall_starts["a.wav"] = time.time() - 50.0
        h._file_paused_starts["a.wav"] = 0.0
        h._session._paused_total = 20.0            # all of it inside this file
        self.assertAlmostEqual(h._file_elapsed("a.wav"), 30.0, delta=1.0)

    def test_an_unknown_file_reads_zero(self):
        self.assertEqual(self._harness()._file_elapsed("never-seen.wav"), 0.0)


class _RunTotalHarness:
    def __init__(self, paths, statuses, durations=None):
        from tests.helpers import install_file_queue
        install_file_queue(self, paths, statuses)
        self.file_durations = dict(durations or {})
        self._batch_audio_done = 0.0


class TestTheRunKnowsItsAudioUpFront(unittest.TestCase):
    """The run states how much audio it covers, so the figure has to be the
    whole batch from the first second rather than one that grows as each
    file starts."""

    def _total(self, harness):
        from hebrewscribe.ui.app import TranscriberApp
        return TranscriberApp._run_audio_total(harness)

    def test_before_anything_starts_it_is_the_whole_queue(self):
        h = _RunTotalHarness(["a", "b", "c"], {p: "queued" for p in "abc"},
                             {"a": 60.0, "b": 30.0, "c": 10.0})
        self.assertEqual(self._total(h), 100.0)

    def test_files_that_have_started_still_count(self):
        h = _RunTotalHarness(["a", "b"], {"a": "done", "b": "queued"},
                             {"a": 60.0, "b": 30.0})
        h._run_started_paths.add("a")
        self.assertEqual(self._total(h), 90.0)

    def test_a_file_from_an_earlier_run_is_not_counted(self):
        h = _RunTotalHarness(["old", "a"], {"old": "done", "a": "queued"},
                             {"old": 500.0, "a": 30.0})
        self.assertEqual(self._total(h), 30.0)

    def test_a_file_whose_length_is_unknown_adds_nothing(self):
        h = _RunTotalHarness(["a", "b"], {p: "queued" for p in "ab"},
                             {"a": 60.0})
        self.assertEqual(self._total(h), 60.0)

    def test_removing_a_queued_file_shrinks_the_total(self):
        h = _RunTotalHarness(["a", "b"], {p: "queued" for p in "ab"},
                             {"a": 60.0, "b": 30.0})
        h.file_paths.remove("b")
        self.assertEqual(self._total(h), 60.0)

    def test_it_is_never_less_than_the_audio_already_transcribed(self):
        # A file removed after it finished leaves the queue, not the total.
        h = _RunTotalHarness(["a"], {"a": "queued"}, {"a": 30.0})
        h._batch_audio_done = 90.0
        self.assertEqual(self._total(h), 90.0)


class TestRunTotalFollowsTheQueue(unittest.TestCase):
    """Files can leave the queue mid-run, so the denominator has to move.

    Counted per run — Done and Failed rows from earlier runs stay in the tree
    and are not part of this one.
    """

    def _total(self, harness):
        from hebrewscribe.ui.app import TranscriberApp
        return TranscriberApp.run_total(harness)

    def test_at_the_start_it_is_the_queued_count(self):
        h = _RunTotalHarness(["a", "b", "c"], {p: "queued" for p in "abc"})
        self.assertEqual(self._total(h), 3)

    def test_started_files_still_count_after_they_finish(self):
        h = _RunTotalHarness(["a", "b", "c"],
                             {"a": "done", "b": "running", "c": "queued"})
        h._run_started_paths.update({"a", "b"})
        self.assertEqual(self._total(h), 3)

    def test_removing_a_queued_file_shrinks_the_total(self):
        h = _RunTotalHarness(["a", "b", "c"],
                             {"a": "done", "b": "running", "c": "queued"})
        h._run_started_paths.update({"a", "b"})
        h.file_paths.remove("c")
        self.assertEqual(self._total(h), 2)

    def test_rows_from_an_earlier_run_are_not_counted(self):
        h = _RunTotalHarness(["old", "a"], {"old": "done", "a": "queued"})
        self.assertEqual(self._total(h), 1)

    def test_a_file_restarted_after_recovery_counts_once(self):
        h = _RunTotalHarness(["a"], {"a": "running"})
        h._run_started_paths.add("a")
        h._run_started_paths.add("a")
        self.assertEqual(self._total(h), 1)

    def test_it_never_reports_zero(self):
        # The value drives a progress bar maximum.
        h = _RunTotalHarness([], {})
        self.assertGreaterEqual(self._total(h), 1)


class _TextWidget:
    def __init__(self, content=""):
        self._content = content

    def get(self, start, end):
        return self._content


class TestRunBusyMessagesAreOneVoice(unittest.TestCase):
    """One state, one title, one sentence — across all six controls."""

    def test_every_refusal_uses_the_shared_title(self):
        from hebrewscribe.ui.app import TranscriberApp
        shown = []

        class _App:
            _RUN_BUSY_TITLE = TranscriberApp._RUN_BUSY_TITLE
            _run_busy_message = TranscriberApp._run_busy_message

        app = _App()
        with patch("hebrewscribe.ui.app.messagebox.showinfo",
                   side_effect=lambda t, m, **k: shown.append((t, m))):
            TranscriberApp._notify_run_busy(app, "the self-test can't start.")
            TranscriberApp._notify_run_busy(app, "another one can't start.")
        self.assertEqual({t for t, _ in shown}, {TranscriberApp._RUN_BUSY_TITLE})
        for _title, message in shown:
            self.assertIn("A transcription is running", message)
            self.assertIn("Wait for it to finish", message)

    def test_the_refusal_names_its_parent_window(self):
        # Without a parent, Tk places the dialog on the screen rather than
        # over the window, and on macOS it can fall behind it.
        from hebrewscribe.ui.app import TranscriberApp
        seen = {}

        class _App:
            _RUN_BUSY_TITLE = TranscriberApp._RUN_BUSY_TITLE
            _run_busy_message = TranscriberApp._run_busy_message

        app = _App()
        with patch("hebrewscribe.ui.app.messagebox.showinfo",
                   side_effect=lambda t, m, **k: seen.update(k)):
            TranscriberApp._notify_run_busy(app, "nothing can happen.")
        self.assertIs(seen.get("parent"), app)


class TestEveryDialogNamesItsParent(unittest.TestCase):
    """A message box without a parent is not anchored to the window."""

    _DIALOGS = {"showinfo", "showerror", "showwarning", "askyesno"}

    def test_no_messagebox_call_omits_parent(self):
        import ast
        source = Path(__file__).resolve().parent.parent.parent / "hebrewscribe" / "ui" / "app.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        offenders = [
            f"app.py:{node.lineno} {node.func.attr}"
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in self._DIALOGS
            and not any(kw.arg == "parent" for kw in node.keywords)
        ]
        self.assertEqual(offenders, [])


class TestPauseEventsAlwaysPair(unittest.TestCase):
    """The GUI restarts its elapsed clock on "resumed" and nothing else."""

    class _Host(MockApp):
        """A paused host that asks to stop the moment the worker notices."""

        def __init__(self):
            super().__init__()
            self.pause_event.clear()
            self.kinds = []

        def post_event(self, kind, **payload):
            self.kinds.append(kind)
            # "Stop after current" arrives while the worker sits paused.
            if kind == "paused" and not self.stop_requested:
                self.stop_requested = True

    def test_stopping_while_paused_still_reports_resumed(self):
        from hebrewscribe.core.worker import wait_if_paused
        host = self._Host()
        wait_if_paused(host)
        self.assertIn("paused", host.kinds)
        self.assertEqual(host.kinds[-1], "resumed",
                         "an unpaired 'paused' leaves the GUI clock stopped")

    def test_the_ordinary_path_reports_resumed_too(self):
        from hebrewscribe.core.worker import wait_if_paused
        host = self._Host()
        host.pause_event.set()
        wait_if_paused(host)
        self.assertEqual(host.kinds, ["resumed"])


RUN_TITLE = "[1/3 · 42%] a.wav — HebrewScribe"


class _BlinkHarness:
    """The window title, and the three methods that blink it."""

    _start_pause_blink = TranscriberApp._start_pause_blink
    _do_pause_blink = TranscriberApp._do_pause_blink
    _stop_pause_blink = TranscriberApp._stop_pause_blink

    def __init__(self):
        self._title = RUN_TITLE
        # Set means running; cleared is the paused state the blink runs in.
        self.pause_event = threading.Event()
        self.scheduled = []
        self.cancelled = []

    def title(self, text=None):
        if text is None:
            return self._title
        self._title = text

    def after(self, _ms, func):
        self.scheduled.append(func)
        return f"after#{len(self.scheduled)}"

    def after_cancel(self, after_id):
        self.cancelled.append(after_id)


class TestAPauseNeverLeavesTheWindowUnnamed(unittest.TestCase):
    """The blink alternates the title with a run of spaces. Resuming,
    stopping after the current file and cancelling all end the blink, and
    any of them can land on the blank frame — after which nothing renames
    the window until the next progress report, which the openai-whisper
    engine never sends."""

    def _blinking_blank(self):
        h = _BlinkHarness()
        h._start_pause_blink()
        h.scheduled.pop()()  # the frame after "[PAUSED]" is the blank one
        self.assertTrue(h.title().startswith(" "), h.title())
        return h

    def test_the_run_gets_its_title_back(self):
        h = self._blinking_blank()
        h._stop_pause_blink()
        self.assertEqual(h.title(), RUN_TITLE)

    def test_the_pending_frame_is_cancelled(self):
        h = self._blinking_blank()
        h._stop_pause_blink()
        self.assertEqual(len(h.cancelled), 1)

    def test_a_second_pause_captures_nothing_new(self):
        """It is already blinking, so the title to come back to is a
        blink frame — the one it started from is the right one."""
        h = self._blinking_blank()
        h._start_pause_blink()
        h._stop_pause_blink()
        self.assertEqual(h.title(), RUN_TITLE)

    def test_one_pause_runs_one_blink(self):
        h = self._blinking_blank()
        before = len(h.scheduled)
        h._start_pause_blink()
        self.assertEqual(len(h.scheduled), before)

    def test_a_run_that_never_paused_keeps_its_title(self):
        h = _BlinkHarness()
        h._stop_pause_blink()
        self.assertEqual(h.title(), RUN_TITLE)


class TestQueueOverflowIsMeasuredInPixels(unittest.TestCase):
    """The horizontal scrollbar answers to hidden content, not to rounding."""

    def test_a_fully_visible_row_hides_nothing(self):
        from hebrewscribe.ui.app import hidden_scroll_px
        self.assertEqual(hidden_scroll_px(0.0, 1.0, 716), 0.0)

    def test_a_cut_off_column_is_reported_in_pixels(self):
        from hebrewscribe.ui.app import hidden_scroll_px
        # 716 px of an 843 px row on screen leaves 127 px past the edge.
        self.assertAlmostEqual(hidden_scroll_px(0.0, 0.85, 716), 126.4, places=1)

    def test_an_unmapped_tree_reports_nothing(self):
        from hebrewscribe.ui.app import hidden_scroll_px
        self.assertEqual(hidden_scroll_px(0.0, 0.0, 716), 0.0)
        self.assertEqual(hidden_scroll_px(0.0, 1.0, 0), 0.0)

    def test_a_row_that_misses_the_edge_by_a_few_pixels_does_not_overflow(self):
        from hebrewscribe.ui.app import queue_overflows
        self.assertFalse(queue_overflows(0.0, 0.9916, 716))

    def test_a_cut_off_column_does_overflow(self):
        from hebrewscribe.ui.app import queue_overflows
        self.assertTrue(queue_overflows(0.0, 0.85, 716))

    def test_a_row_with_nothing_past_the_edge_does_not_overflow(self):
        from hebrewscribe.ui.app import queue_overflows
        self.assertFalse(queue_overflows(0.0, 1.0, 716))

    def test_a_queued_file_below_the_fold_overflows_downward(self):
        from hebrewscribe.ui.app import queue_overflows
        # A 500 px list showing 95% of itself hides ~26 px — one row.
        self.assertTrue(queue_overflows(0.0, 0.95, 500))


class _FakeBar:
    """Stands in for a ttk.Scrollbar, recording what it was asked to do."""

    def __init__(self):
        self.fractions = None
        self.shown = None

    def set(self, first, last):
        self.fractions = (first, last)

    def grid(self):
        self.shown = True

    def grid_remove(self):
        self.shown = False


class TestQueueScrollbarsFollowTheirContent(unittest.TestCase):
    """Both queue scrollbars appear only while content sits out of view."""

    def test_a_full_view_leaves_the_bar_hidden(self):
        from hebrewscribe.ui.app import sync_queue_scrollbar
        bar = _FakeBar()
        self.assertFalse(sync_queue_scrollbar(bar, 0.0, 1.0, 716))
        self.assertIs(bar.shown, False)

    def test_content_out_of_view_shows_the_bar(self):
        from hebrewscribe.ui.app import sync_queue_scrollbar
        bar = _FakeBar()
        self.assertTrue(sync_queue_scrollbar(bar, 0.0, 0.85, 716))
        self.assertIs(bar.shown, True)

    def test_the_thumb_tracks_the_view_even_while_the_bar_is_hidden(self):
        from hebrewscribe.ui.app import sync_queue_scrollbar
        bar = _FakeBar()
        sync_queue_scrollbar(bar, 0.0, 1.0, 716)
        self.assertEqual(bar.fractions, (0.0, 1.0))
        sync_queue_scrollbar(bar, 0.2, 0.6, 716)
        self.assertEqual(bar.fractions, (0.2, 0.6))


class _PackedBar:
    """Stands in for a packed ttk.Scrollbar, recording its geometry calls."""

    def __init__(self, packed=False):
        self.fractions = None
        self.pack_calls = []
        self.forgotten = 0
        self._manager = "pack" if packed else ""

    def set(self, first, last):
        self.fractions = (first, last)

    def winfo_manager(self):
        return self._manager

    def pack(self, **kwargs):
        self.pack_calls.append(kwargs)
        self._manager = "pack"

    def pack_forget(self):
        self.forgotten += 1
        self._manager = ""


class _PackedBox:
    """A transcript box as its scrollbar reads it: a height, and identity."""

    def __init__(self, height=500):
        self._height = height

    def winfo_height(self):
        return self._height


class TestATranscriptBarIsThereOnlyWhenThereIsMoreToRead(unittest.TestCase):
    """The live transcript and the batch preview each carry a bar while their
    text runs past the box, and none while all of it is on screen. The bar
    goes into the cavity ahead of the box, so a box asking for more width
    than its pane has cannot squeeze it out."""

    def test_a_transcript_that_fits_carries_no_bar(self):
        from hebrewscribe.ui.app import sync_transcript_scrollbar
        bar, box = _PackedBar(), _PackedBox()
        self.assertFalse(sync_transcript_scrollbar(bar, box, 0.0, 1.0))
        self.assertEqual(bar.pack_calls, [])

    def test_a_transcript_past_the_box_brings_the_bar_on_screen(self):
        from hebrewscribe.ui.app import sync_transcript_scrollbar
        bar, box = _PackedBar(), _PackedBox()
        self.assertTrue(sync_transcript_scrollbar(bar, box, 0.0, 0.2))
        self.assertEqual(len(bar.pack_calls), 1)

    def test_the_bar_takes_its_width_ahead_of_the_box_it_serves(self):
        from hebrewscribe.ui.app import sync_transcript_scrollbar
        bar, box = _PackedBar(), _PackedBox()
        sync_transcript_scrollbar(bar, box, 0.0, 0.2)
        self.assertIs(bar.pack_calls[0]["before"], box)
        self.assertEqual(bar.pack_calls[0]["side"], "right")

    def test_a_transcript_read_back_to_one_screen_puts_the_bar_away(self):
        from hebrewscribe.ui.app import sync_transcript_scrollbar
        bar, box = _PackedBar(packed=True), _PackedBox()
        self.assertFalse(sync_transcript_scrollbar(bar, box, 0.0, 1.0))
        self.assertEqual(bar.forgotten, 1)

    def test_a_bar_already_on_screen_is_not_packed_a_second_time(self):
        from hebrewscribe.ui.app import sync_transcript_scrollbar
        bar, box = _PackedBar(), _PackedBox()
        sync_transcript_scrollbar(bar, box, 0.0, 0.2)
        sync_transcript_scrollbar(bar, box, 0.1, 0.3)
        self.assertEqual(len(bar.pack_calls), 1)

    def test_the_thumb_tracks_the_view_even_while_the_bar_is_away(self):
        from hebrewscribe.ui.app import sync_transcript_scrollbar
        bar, box = _PackedBar(), _PackedBox()
        sync_transcript_scrollbar(bar, box, 0.0, 1.0)
        self.assertEqual(bar.fractions, (0.0, 1.0))

    def test_a_box_with_no_height_yet_carries_no_bar(self):
        from hebrewscribe.ui.app import sync_transcript_scrollbar
        # Tk answers 1 for a box it has not laid out, and 0 for one with no
        # window at all; neither is a pane a bar may be measured against.
        for height in (0, 1):
            bar, box = _PackedBar(), _PackedBox(height=height)
            self.assertFalse(sync_transcript_scrollbar(bar, box, 0.0, 0.2))
            self.assertEqual(bar.pack_calls, [])

    def test_the_bar_reads_the_fractions_tk_hands_a_scroll_command(self):
        from hebrewscribe.ui.app import sync_transcript_scrollbar
        bar, box = _PackedBar(), _PackedBox()
        self.assertTrue(sync_transcript_scrollbar(bar, box, "0.0", "0.2"))


if __name__ == "__main__":
    unittest.main()


class TestEscapeNeverReachesTheRunCancel(unittest.TestCase):
    """<Escape> is bound with bind_all to cancel a running transcription, and
    the "all" bindtag sits behind every widget in every window. The shortcut
    ignores a key typed into another window, but it cannot tell one widget of
    the main window from another: a handler bound there that closes on Escape
    without returning "break" raises the cancel prompt as well, and its
    default button discards the file being transcribed. Every Escape handler
    in the GUI stops the event, wherever it is bound.
    """

    @staticmethod
    def _module():
        import ast
        from pathlib import Path

        import hebrewscribe.ui.app as app_mod
        source = Path(app_mod.__file__).read_text(encoding="utf-8")
        return ast.parse(source), ast

    @staticmethod
    def _scopes_around(tree, ast, target):
        """The scopes enclosing *target*, innermost first.

        A bare name is resolved through the enclosing defs and then the
        module, skipping class bodies, and the search below follows the same
        path: a def of that name written elsewhere in the file is not the one
        the binding reaches.
        """
        chain = []

        def descend(node, enclosing):
            if node is target:
                chain.extend(reversed(enclosing))
                return True
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                 ast.Module)):
                enclosing = enclosing + [node]
            return any(descend(child, enclosing)
                       for child in ast.iter_child_nodes(node))

        descend(tree, [])
        return chain

    @classmethod
    def _defs_in(cls, node, ast):
        """The defs written in *node*'s own scope, not in one nested inside."""
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                yield child          # its body is a scope of its own
            elif not isinstance(child, ast.ClassDef):
                yield from cls._defs_in(child, ast)

    @classmethod
    def _handler_def(cls, tree, ast, call, name):
        """The def *name* stands for where *call* is written, or None."""
        for scope in cls._scopes_around(tree, ast, call):
            for node in cls._defs_in(scope, ast):
                if node.name == name:
                    return node
        return None

    @staticmethod
    def _breaks(node, ast):
        return any(
            isinstance(n, ast.Return)
            and isinstance(n.value, ast.Constant)
            and n.value.value == "break"
            for n in ast.walk(node)
        )

    def _escape_bindings(self, tree, ast):
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "bind"
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and node.args[0].value == "<Escape>"):
                yield node

    def test_at_least_one_escape_binding_is_present(self):
        # Guards the scan itself: a rename would otherwise make it vacuous.
        tree, ast = self._module()
        self.assertGreaterEqual(len(list(self._escape_bindings(tree, ast))), 3)

    def test_no_escape_handler_is_a_bare_lambda(self):
        tree, ast = self._module()
        for call in self._escape_bindings(tree, ast):
            handler = call.args[1] if len(call.args) > 1 else None
            self.assertNotIsInstance(
                handler, ast.Lambda,
                f"line {call.lineno}: a lambda cannot return \"break\"")

    def test_every_escape_handler_stops_the_event(self):
        tree, ast = self._module()
        for call in self._escape_bindings(tree, ast):
            handler = call.args[1]
            if isinstance(handler, ast.Name):
                name = handler.id
            elif isinstance(handler, ast.Call) and isinstance(handler.func, ast.Name):
                name = handler.func.id      # a factory returning the handler
            else:
                self.fail(f"line {call.lineno}: unrecognised Escape handler")
            found = self._handler_def(tree, ast, call, name)
            self.assertIsNotNone(
                found, f"line {call.lineno}: no def named {name} in scope")
            self.assertTrue(
                self._breaks(found, ast),
                f"line {call.lineno}: {name} does not return \"break\", so "
                f"bind_all's <Escape> fires too")

    def test_a_namesake_in_another_scope_is_not_the_handler(self):
        """Names like _dismiss are generic enough to repeat, and a binding is
        answered by the def in scope where it is written. Reading one from
        elsewhere in the file would let a leaky handler pass the scan above.
        """
        import ast
        import textwrap

        source = textwrap.dedent('''
            class App:
                def close(self):
                    def _dismiss(event=None):
                        return "break"

                def open_menu(self):
                    def _dismiss(event=None):
                        self.close()
                    menu.bind("<Escape>", _dismiss)
        ''')
        tree = ast.parse(source)
        call, = self._escape_bindings(tree, ast)
        found = self._handler_def(tree, ast, call, "_dismiss")
        self.assertEqual(found.lineno, 8)
        self.assertFalse(self._breaks(found, ast))

    def test_the_shared_dismiss_helper_stops_the_event(self):
        from hebrewscribe.ui.app import TranscriberApp

        class _Dlg:
            def __init__(self):
                self.bindings = {}
                self.protocols = {}

            def bind(self, seq, func):
                self.bindings[seq] = func

            def protocol(self, name, func):
                self.protocols[name] = func

        calls = []
        dlg = _Dlg()
        TranscriberApp._bind_dialog_dismiss(object(), dlg, lambda: calls.append(1))
        for seq in ("<Escape>", "<Return>"):
            self.assertEqual(dlg.bindings[seq](), "break")
        self.assertIn("WM_DELETE_WINDOW", dlg.protocols)
        dlg.protocols["WM_DELETE_WINDOW"]()
        self.assertEqual(len(calls), 3)


class _FakeTree:
    def __init__(self, rows, xview, yview, width, height):
        self._rows = rows
        self._xview = xview
        self._yview = yview
        self._width = width
        self._height = height

    def get_children(self):
        return tuple(range(self._rows))

    def xview(self):
        return self._xview

    def yview(self):
        return self._yview

    def winfo_width(self):
        return self._width

    def winfo_height(self):
        return self._height


class TestAnEmptyQueueCarriesNoScrollbar(unittest.TestCase):
    """A run narrows the queue panel, so the columns really do overflow it and
    the bar is right to appear. Clearing the queue afterwards changes no view
    fraction, so nothing else would take the bar away — an empty list would
    keep a scrollbar for the rest of the session.
    """

    def test_overflow_with_rows_still_shows_the_bar(self):
        from hebrewscribe.ui.app import sync_queue_scrollbar
        bar = _FakeBar()
        self.assertTrue(sync_queue_scrollbar(bar, 0.0, 0.9149, 606, has_rows=True))
        self.assertIs(bar.shown, True)

    def test_the_same_overflow_with_no_rows_does_not(self):
        from hebrewscribe.ui.app import sync_queue_scrollbar
        bar = _FakeBar()
        self.assertFalse(sync_queue_scrollbar(bar, 0.0, 0.9149, 606, has_rows=False))
        self.assertIs(bar.shown, False)

    def test_the_thumb_is_still_set_when_the_bar_is_hidden(self):
        # A bar that comes back must already sit in the right place.
        from hebrewscribe.ui.app import sync_queue_scrollbar
        bar = _FakeBar()
        sync_queue_scrollbar(bar, 0.0, 0.9149, 606, has_rows=False)
        self.assertEqual(bar.fractions, (0.0, 0.9149))

    def test_has_rows_defaults_to_true(self):
        from hebrewscribe.ui.app import sync_queue_scrollbar
        bar = _FakeBar()
        self.assertTrue(sync_queue_scrollbar(bar, 0.0, 0.9149, 606))


class TestQueueBarsAreReDecidedTogether(unittest.TestCase):
    """sync_queue_bars is the one owner: emptying the queue and resizing the
    panel both reach it, and neither fires a scroll command on its own."""

    @staticmethod
    def _app(rows, xview=(0.0, 0.9149), yview=(0.0, 1.0), width=606, height=510):
        from hebrewscribe.ui.app import TranscriberApp

        class _App:
            sync_queue_bars = TranscriberApp.sync_queue_bars

        app = _App()
        app.file_tree = _FakeTree(rows, xview, yview, width, height)
        app._queue_hsb = _FakeBar()
        app._queue_vsb = _FakeBar()
        return app

    def test_an_emptied_queue_hides_both_bars(self):
        app = self._app(rows=0, yview=(0.0, 0.5))
        app.sync_queue_bars()
        self.assertIs(app._queue_hsb.shown, False)
        self.assertIs(app._queue_vsb.shown, False)

    def test_a_narrowed_panel_with_rows_shows_the_horizontal_bar(self):
        app = self._app(rows=1)
        app.sync_queue_bars()
        self.assertIs(app._queue_hsb.shown, True)
        self.assertIs(app._queue_vsb.shown, False)

    def test_rows_beyond_the_view_show_the_vertical_bar(self):
        app = self._app(rows=30, xview=(0.0, 1.0), yview=(0.0, 0.5))
        app.sync_queue_bars()
        self.assertIs(app._queue_hsb.shown, False)
        self.assertIs(app._queue_vsb.shown, True)

    def test_it_survives_being_called_before_the_tree_exists(self):
        from hebrewscribe.ui.app import TranscriberApp

        class _App:
            sync_queue_bars = TranscriberApp.sync_queue_bars

        TranscriberApp.sync_queue_bars(_App())   # must not raise


class _PauseHost(MockApp):
    """The shared host with its pause_event held down."""

    def __init__(self, paused=False, stop=False):
        super().__init__()
        if paused:
            self.pause_event.clear()
        self.stop_requested = stop

    def kinds(self):
        return [k for k, _ in self.events]


class _DivergentClocks:
    """A machine whose two clocks disagree about how long the pause lasted.

    time.time() runs on through the blocked interval while the monotonic
    reading stays put, so the figure that comes back names the clock that
    measured it.
    """

    SUSPENDED = 20.0

    def __init__(self):
        self.wall = 1_000_000.0
        self._sleeps = 0

    def time(self):
        return self.wall

    def monotonic(self):
        return 500.0

    def sleep(self, seconds):
        self._sleeps += 1
        if self._sleeps > 100:
            raise AssertionError("the pause was never released")
        self.wall += self.SUSPENDED


class _ReleasedOnNoticeHost(_PauseHost):
    """Paused, and released the moment the worker reports the pause."""

    def __init__(self):
        super().__init__(paused=True)

    def post_event(self, kind, **payload):
        super().post_event(kind, **payload)
        if kind == "paused":
            self.pause_event.set()


class _StoppedOnNoticeHost(_PauseHost):
    """Paused, and asked to stop the moment the worker reports the pause."""

    def __init__(self):
        super().__init__(paused=True)

    def post_event(self, kind, **payload):
        super().post_event(kind, **payload)
        if kind == "paused":
            self.stop_requested = True


class TestAFilesOwnClockIgnoresThePause(unittest.TestCase):
    """The batch clock already subtracts paused time. The per-file speed and
    time-remaining divided by the raw wall clock, so pausing a run left the
    file it was on reporting a speed it never ran at."""

    def test_an_unpaused_wait_costs_nothing(self):
        from hebrewscribe.core.worker import wait_if_paused
        host = _PauseHost(paused=False)
        self.assertEqual(wait_if_paused(host), 0.0)

    def test_a_pause_reports_how_long_it_blocked(self):
        from hebrewscribe.core.worker import wait_if_paused
        host = _PauseHost(paused=True)
        release = threading.Timer(0.35, host.pause_event.set)
        release.start()
        try:
            blocked = wait_if_paused(host)
        finally:
            release.cancel()
        self.assertGreaterEqual(blocked, 0.3)
        self.assertLess(blocked, 5.0)
        self.assertIn("paused", host.kinds())
        self.assertIn("resumed", host.kinds())

    def test_stop_during_a_pause_still_reports_its_time(self):
        """The figure Stop hands back is the time the worker really sat
        blocked, so a run stopped from a pause still gets the pause back."""
        from hebrewscribe.core.worker import wait_if_paused

        class _StopsOnceItHasWaited(_PauseHost):
            """Asks to stop only after the worker has sat paused a while.

            Stopping on the first notice returns before the loop has slept
            at all, and a figure measured across no wait pins nothing.
            """

            def post_event(self, kind, **payload):
                super().post_event(kind, **payload)
                if self.kinds().count("paused") >= 2:
                    self.stop_requested = True

        host = _StopsOnceItHasWaited(paused=True)
        blocked = wait_if_paused(host)
        # Two of the loop's 0.15 s waits went by before the stop was seen.
        self.assertGreaterEqual(blocked, 0.25)
        self.assertLess(blocked, 5.0)
        self.assertIn("paused", host.kinds())
        self.assertEqual(host.kinds()[-1], "resumed")

    def test_the_final_figure_leaves_the_pause_out(self):
        from hebrewscribe.core.worker import _completion_progress
        from pathlib import Path

        unpaused = _PauseHost()
        _completion_progress(unpaused, Path("a.mp3"),
                             time.time() - 30.0, 60.0, 60.0, 0.0)
        paused = _PauseHost()
        _completion_progress(paused, Path("a.mp3"),
                             time.time() - 50.0, 60.0, 60.0, 20.0)

        def figures(host):
            _kind, payload = host.events[-1]
            return payload["elapsed"], payload["speed"]

        plain_elapsed, plain_speed = figures(unpaused)
        held_elapsed, held_speed = figures(paused)
        # Same 30 s of work either way: 20 s of the 50 s was a pause.
        self.assertAlmostEqual(plain_elapsed, held_elapsed, places=1)
        self.assertAlmostEqual(plain_speed, held_speed, places=2)
        self.assertAlmostEqual(held_speed, 2.0, places=1)

    def test_elapsed_never_goes_negative_on_a_clock_skew(self):
        from hebrewscribe.core.worker import _completion_progress
        from pathlib import Path
        host = _PauseHost()
        _completion_progress(host, Path("a.mp3"), time.time(), 60.0,
                             60.0, 99.0)
        self.assertGreaterEqual(host.events[-1][1]["elapsed"], 0.0)

    def test_the_pause_is_measured_on_the_clock_it_is_subtracted_from(self):
        from hebrewscribe.core import hosts
        clocks = _DivergentClocks()
        host = _ReleasedOnNoticeHost()
        with patch.object(hosts, "time", clocks):
            blocked = hosts.wait_if_paused(host)
        self.assertAlmostEqual(
            blocked, _DivergentClocks.SUSPENDED, places=6,
            msg="the callers subtract this from a time.time() interval, so it "
                "has to be measured on time.time() too")
        self.assertEqual(host.kinds(), ["paused", "resumed"])

    def test_a_pause_that_ends_in_a_stop_is_measured_the_same_way(self):
        from hebrewscribe.core import hosts
        clocks = _DivergentClocks()
        host = _StoppedOnNoticeHost()
        with patch.object(hosts, "time", clocks):
            blocked = hosts.wait_if_paused(host)
        self.assertAlmostEqual(blocked, _DivergentClocks.SUSPENDED, places=6)


class TestBothScrollbarSyncCallSitesArePresent(unittest.TestCase):
    """sync_queue_bars only fixes anything from the two places that call it,
    and both live inside closures over real Tk widgets that a headless test
    cannot drive. Without this, removing both calls leaves the whole suite
    green while the bar goes back to outliving its rows."""

    @staticmethod
    def _tree():
        import ast
        from pathlib import Path

        import hebrewscribe.ui.app as app_mod
        return ast.parse(Path(app_mod.__file__).read_text(encoding="utf-8")), ast

    def _enclosing_functions(self, name):
        """Names of the functions whose body contains a call to self.<name>."""
        tree, ast = self._tree()
        found = set()
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for inner in ast.walk(node):
                if (isinstance(inner, ast.Call)
                        and isinstance(inner.func, ast.Attribute)
                        and inner.func.attr == name
                        and isinstance(inner.func.value, ast.Name)
                        and inner.func.value.id == "self"):
                    found.add(node.name)
        return found

    def test_the_row_rebuild_re_decides_the_bars(self):
        # Emptying the queue moves no view fraction, so nothing else asks.
        self.assertIn("refresh_file_tree",
                      self._enclosing_functions("sync_queue_bars"))

    def test_the_panel_resize_re_decides_them_too(self):
        # A run narrows the panel around unchanged columns — also silent.
        self.assertIn("_on_tree_resize",
                      self._enclosing_functions("sync_queue_bars"))

    def test_the_scroll_commands_still_pass_the_row_count(self):
        # Without has_rows the bar reappears on the next scroll event.
        import ast
        from pathlib import Path

        import hebrewscribe.ui.app as app_mod
        source = Path(app_mod.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        calls = [n for n in ast.walk(tree)
                 if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Name)
                 and n.func.id == "sync_queue_scrollbar"]
        self.assertGreaterEqual(len(calls), 4)
        for call in calls:
            self.assertIn("has_rows", [kw.arg for kw in call.keywords],
                          f"line {call.lineno}: no has_rows")


class TestTheRunsOwnClocksStartWithTheRun(unittest.TestCase):
    """The elapsed reading and the device reading both stop the moment
    there is no live worker thread, and starting the session is what
    creates that thread. Scheduled before it, each returns at once and
    never reschedules, so neither ever refreshes again."""

    @staticmethod
    def _first_lines(func_name):
        """Where each ``self.x()`` call in *func_name* first appears."""
        import ast
        from pathlib import Path

        import hebrewscribe.ui.app as app_mod
        tree = ast.parse(Path(app_mod.__file__).read_text(encoding="utf-8"))
        func = next(node for node in ast.walk(tree)
                    if isinstance(node, ast.FunctionDef)
                    and node.name == func_name)
        lines = {}
        for node in ast.walk(func):
            if not (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)):
                continue
            target = node.func.value
            if isinstance(target, ast.Name) and target.id == "self":
                lines.setdefault(node.func.attr, node.lineno)
            elif (isinstance(target, ast.Attribute)
                  and target.attr == "_session"):
                lines.setdefault(f"_session.{node.func.attr}", node.lineno)
        return lines

    def setUp(self):
        self.lines = self._first_lines("start_transcription")

    def test_the_session_is_started_at_all(self):
        self.assertIn("_session.start", self.lines)

    def test_the_elapsed_clock_starts_after_it(self):
        self.assertLess(self.lines["_session.start"],
                        self.lines["_start_elapsed_ticker"])

    def test_the_device_reading_starts_after_it_too(self):
        self.assertLess(self.lines["_session.start"],
                        self.lines["_refresh_vram"])


class _FakeLabel:
    def __init__(self, foreground=""):
        self._fg = foreground

    def cget(self, option):
        return self._fg

    def configure(self, **kwargs):
        if "foreground" in kwargs:
            self._fg = kwargs["foreground"]


class _FakeVar:
    def __init__(self, value=""):
        self._value = value

    def get(self):
        return self._value

    def set(self, value):
        self._value = value


class _FakeLevelBar:
    def place_configure(self, **kwargs):
        pass


class TestStopKeepsTheSentenceStillArriving(unittest.TestCase):
    """The recorder says a sentence is still being transcribed, then reports
    the session stopped. Both land on the same status label, so the second has
    to yield to the first — the sentence is the news the user is waiting for.
    """

    @staticmethod
    def _app(status_text, foreground):
        from hebrewscribe.ui.app import TranscriberApp

        class _App:
            _handle_event = TranscriberApp._handle_event
            _reset_record_button = TranscriberApp._reset_record_button
            CLR_ERROR_FG = "#ff0000"
            record_button = None

            def _set_recording_locked(self, locked):
                pass

            def _show_plan_card(self):
                self.plan_shown += 1

        app = _App()
        app.plan_shown = 0
        app._recorder = object()
        app._rec_status_var = _FakeVar(status_text)
        app._rec_status_label = _FakeLabel(foreground)
        app._rec_level_bar = _FakeLevelBar()
        return app

    def test_an_unfinished_stop_leaves_the_notice_up(self):
        app = self._app("Still finishing the last sentence.", "#333333")
        app._handle_event("rec_stopped", {"finished": False})
        self.assertEqual(app._rec_status_var.get(),
                         "Still finishing the last sentence.")

    def test_a_finished_stop_says_so(self):
        app = self._app("● Transcribing…", "#333333")
        app._handle_event("rec_stopped", {"finished": True})
        self.assertEqual(app._rec_status_var.get(), "Recording stopped")

    def test_a_payload_without_the_flag_still_says_so(self):
        app = self._app("● Transcribing…", "#333333")
        app._handle_event("rec_stopped", {})
        self.assertEqual(app._rec_status_var.get(), "Recording stopped")

    def test_an_error_still_outranks_both(self):
        app = self._app("Error: no microphone", "#ff0000")
        app._handle_event("rec_stopped", {"finished": True})
        self.assertEqual(app._rec_status_var.get(), "Error: no microphone")

    def test_the_lock_is_released_either_way(self):
        app = self._app("Still finishing the last sentence.", "#333333")
        app._handle_event("rec_stopped", {"finished": False})
        self.assertIsNone(app._recorder)


class TestStoppingDictationGivesTheStartButtonBack(unittest.TestCase):
    """Dictation takes the plan card off the panel, and Start is a control
    inside that card. Stopping has to put the card back, or the only way to
    start a queued batch is a keyboard shortcut or a trip to Settings."""

    def test_the_plan_comes_back_when_recording_stops(self):
        app = TestStopKeepsTheSentenceStillArriving._app("● Transcribing…",
                                                         "#333333")
        app._handle_event("rec_stopped", {"finished": True})
        self.assertEqual(app.plan_shown, 1)

    def test_it_comes_back_after_a_recording_that_failed(self):
        # A recorder that never reached the microphone reports the error and
        # then reports the session over; the panel is handed back either way.
        app = TestStopKeepsTheSentenceStillArriving._app(
            "Error: no microphone", "#ff0000")
        app._handle_event("rec_stopped", {})
        self.assertEqual(app.plan_shown, 1)


class TestATranscriptKeepsItsPermissions(_TempDirCase):
    """A transcript is an ordinary readable file. The temporary file the write
    goes through is created readable by its owner alone, so the mode has to be
    set before the rename carries it across."""

    def test_a_replaced_file_keeps_the_mode_it_had(self):
        from hebrewscribe.core.outputs import write_atomic

        out = self._dir() / "interview.txt"
        out.write_text("old", encoding="utf-8")
        os.chmod(out, 0o644)
        before = os.stat(out).st_mode & 0o7777
        write_atomic(out, "new")
        self.assertEqual(os.stat(out).st_mode & 0o7777, before)
        self.assertEqual(out.read_text(encoding="utf-8"), "new")

    @unittest.skipIf(sys.platform == "win32",
                     "Windows has no group or other permission bits")
    def test_a_new_file_is_readable_beyond_its_owner(self):
        from hebrewscribe.core.outputs import write_atomic

        out = self._dir() / "interview.txt"
        write_atomic(out, "new")
        self.assertTrue(os.stat(out).st_mode & 0o044,
                        "transcript readable by its owner alone")


class _RequeueTree:
    def __init__(self, statuses):
        self._statuses = dict(statuses)

    def exists(self, item_id):
        return item_id in self._statuses

    def item(self, item_id, option):
        return ("name", self._statuses[item_id])

    def set_status(self, item_id, status):
        self._statuses[item_id] = status


class TestRetryRefreshesTheCountsItChanged(unittest.TestCase):
    """Retry resets the rows to Queued and the run then loads a model, which
    takes long enough that a summary waiting on the run's first event would sit
    there contradicting the rows beside it."""

    def _app(self, statuses):
        from hebrewscribe.ui.app import TranscriberApp
        from tests.helpers import install_file_queue

        class _App:
            _requeue_cancelled = TranscriberApp._requeue_cancelled

            def __init__(self):
                self.calls = []
                self.file_errors = {}
                self.file_items = {}
                self.file_tree = None

            def set_tree_row(self, path_str, **kwargs):
                self.file_status[path_str] = kwargs["status"]
                self.file_tree.set_status(self.file_items[path_str],
                                          kwargs["status"])

            def refresh_file_tree(self):
                self.calls.append("refresh_file_tree")

            def update_overall_summary(self):
                self.calls.append("update_overall_summary")

        app = _App()
        install_file_queue(app, list(statuses), dict(statuses))
        app.file_items = {p: f"I{i}" for i, p in enumerate(statuses)}
        app.file_tree = _RequeueTree(
            {app.file_items[p]: s for p, s in statuses.items()})
        app.file_errors = {p: "boom" for p, s in statuses.items()
                           if s == "failed"}
        return app

    def test_a_retry_refreshes_the_summary(self):
        app = self._app({"a.mp3": "failed", "b.mp3": "done"})
        app._requeue_cancelled(include_failed=True)
        self.assertIn("update_overall_summary", app.calls)
        self.assertEqual(app.file_errors, {})

    def test_a_plain_start_refreshes_it_too(self):
        app = self._app({"a.mp3": "cancelled"})
        app._requeue_cancelled()
        self.assertIn("update_overall_summary", app.calls)

    def test_a_failed_row_survives_a_plain_start(self):
        # Only a retry folds failures back in; Start leaves the reason to read.
        app = self._app({"a.mp3": "failed"})
        app._requeue_cancelled()
        self.assertEqual(app.calls, [])
        self.assertEqual(app.file_errors, {"a.mp3": "boom"})


class _StartupSource(unittest.TestCase):
    """Base for the checks that read app.py's own source."""

    @classmethod
    def setUpClass(cls):
        import ast
        source = Path(__file__).resolve().parent.parent.parent / "hebrewscribe" / "ui" / "app.py"
        cls.tree = ast.parse(source.read_text(encoding="utf-8"))
        cls.ast = ast
        cls.init = cls._function(cls.tree, "TranscriberApp", "__init__")

    @staticmethod
    def _function(tree, class_name, func_name):
        import ast
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == class_name:
                for child in node.body:
                    if isinstance(child, ast.FunctionDef) and child.name == func_name:
                        return child
        raise AssertionError(f"{class_name}.{func_name} not found")

    def _self_calls(self, func, name):
        return [node for node in self.ast.walk(func)
                if isinstance(node, self.ast.Call)
                and isinstance(node.func, self.ast.Attribute)
                and node.func.attr == name]


class TestTheWindowArrivesBuilt(_StartupSource):
    """The window is held back until it has its size and its widgets."""

    def test_it_is_hidden_before_the_icon_puts_it_on_screen(self):
        # Setting the icon is what first maps the window, at Tk's own default
        # size. A withdraw below that line would come too late to hide it.
        withdraws = self._self_calls(self.init, "withdraw")
        icons = self._self_calls(self.init, "iconbitmap")
        self.assertTrue(withdraws, "__init__ never withdraws the window")
        self.assertTrue(icons, "__init__ never sets the window icon")
        self.assertLess(min(w.lineno for w in withdraws),
                        min(i.lineno for i in icons))

    def test_it_is_revealed_by_the_last_thing_init_does(self):
        last = self.init.body[-1]
        self.assertIsInstance(last, self.ast.Expr)
        self.assertIsInstance(last.value, self.ast.Call)
        self.assertEqual(last.value.func.attr, "_reveal")

    def test_a_launch_that_fails_still_says_so(self):
        # The window is built hidden, so an exception during construction
        # would otherwise leave the packaged app with nothing on screen.
        main = next(node for node in self.tree.body
                    if isinstance(node, self.ast.FunctionDef) and node.name == "main")
        handlers = [node for node in self.ast.walk(main)
                    if isinstance(node, self.ast.Try)]
        reported = [node for node in self.ast.walk(main)
                    if isinstance(node, self.ast.Call)
                    and isinstance(node.func, self.ast.Name)
                    and node.func.id == "_report_startup_failure"]
        self.assertTrue(handlers, "main() constructs the app unguarded")
        self.assertTrue(reported, "a failed launch reports nothing")


class TestNoEngineIsImportedToListIt(_StartupSource):
    """Listing an engine locates it; importing it is left to its user."""

    def test_populate_backends_never_imports(self):
        populate = self._function(self.tree, "TranscriberApp", "_populate_backends")
        asked = {node.func.attr for node in self.ast.walk(populate)
                 if isinstance(node, self.ast.Call)
                 and isinstance(node.func, self.ast.Attribute)}
        self.assertIn("installed_engines", asked)
        names = {node.id for node in self.ast.walk(populate)
                 if isinstance(node, self.ast.Name)}
        self.assertNotIn("is_package_available", names)

    def test_app_py_does_not_import_a_package_to_check_for_it(self):
        names = {node.id for node in self.ast.walk(self.tree)
                 if isinstance(node, self.ast.Name)}
        self.assertNotIn("is_package_available", names)


class TestBackendListing(unittest.TestCase):
    """What _populate_backends puts in the combobox, what it remembers, and
    the fine-tune controls it settles for the engine it picks."""

    class _Combo(dict):
        pass

    class _Var:
        def __init__(self):
            self.value = None

        def set(self, value):
            self.value = value

        def get(self):
            return self.value

    class _StateWidget:
        """A control that remembers the state it was configured with."""

        def __init__(self, state):
            self._state = state

        def cget(self, option):
            return self._state

        def configure(self, **kwargs):
            self._state = kwargs["state"]

    def _app(self, present, last_backend=""):
        from hebrewscribe.ui.app import TranscriberApp
        app = types.SimpleNamespace()
        app.backend_combo = self._Combo()
        app.backend_var = self._Var()
        app.config_data = {"last_backend": last_backend}
        app._run_locked = False
        app.compute_combo = self._StateWidget("readonly")
        app.batch_size_entry = self._StateWidget("normal")
        app.vad_check = self._StateWidget("normal")
        app._engine_read_controls = [
            (option, widget, free) for option, (widget, free) in zip(
                ("compute_type", "batch_size", "vad_filter"),
                TranscriberApp._free_states([
                    app.compute_combo, app.batch_size_entry, app.vad_check]))]
        app._apply_engine_settings = (
            lambda: TranscriberApp._apply_engine_settings(app))
        self._present = present
        return app

    @staticmethod
    def _states(app):
        return (app.compute_combo.cget("state"),
                app.batch_size_entry.cget("state"),
                app.vad_check.cget("state"))

    @contextlib.contextmanager
    def _probe(self):
        # The registry is what locates each engine's package.
        from hebrewscribe.core import engines
        original = engines.is_package_installed
        engines.is_package_installed = lambda name: name in self._present
        try:
            yield
        finally:
            engines.is_package_installed = original

    def _run(self, app):
        from hebrewscribe.ui.app import TranscriberApp
        with self._probe():
            TranscriberApp._populate_backends(app)

    def test_only_the_engines_present_are_offered(self):
        app = self._app({"faster_whisper"})
        self._run(app)
        self.assertEqual(app.backend_combo["values"], ["faster-whisper"])
        self.assertEqual(app.backend_var.value, "faster-whisper")
        self.assertFalse(app._no_engine_installed)

    def test_a_saved_choice_is_honoured_when_it_is_still_there(self):
        app = self._app({"whisper", "faster_whisper"}, last_backend="faster-whisper")
        self._run(app)
        self.assertEqual(app.backend_var.value, "faster-whisper")

    def test_neither_present_leaves_both_listed_and_is_remembered(self):
        # The combobox is never empty; readiness reports the absence instead.
        app = self._app(set())
        self._run(app)
        self.assertEqual(app.backend_combo["values"],
                         ["faster-whisper", "openai-whisper"])
        self.assertTrue(app._no_engine_installed)

    def test_filling_the_list_settles_the_controls_on_the_engine(self):
        """A saved engine that ignores a fine-tune control has it disabled
        from the moment the list is filled."""
        app = self._app({"whisper", "faster_whisper"},
                        last_backend="openai-whisper")
        self._run(app)
        self.assertEqual(app.backend_var.value, "openai-whisper")
        self.assertEqual(self._states(app),
                         ("disabled", "disabled", "disabled"))

    def test_an_engine_that_reads_them_leaves_them_offered(self):
        app = self._app({"whisper", "faster_whisper"},
                        last_backend="faster-whisper")
        self._run(app)
        self.assertEqual(self._states(app), ("readonly", "normal", "normal"))


class TestTheDeviceIsReadOffTheMainThread(unittest.TestCase):
    """Naming the device imports torch, which the window must not wait for."""

    def test_the_probe_reports_back_on_the_event_queue(self):
        from hebrewscribe.ui.app import TranscriberApp
        app = types.SimpleNamespace(posted=[])
        app.post_event = lambda kind, **payload: app.posted.append(kind)
        started = []
        real_thread = threading.Thread

        def _record(*args, **kwargs):
            thread = real_thread(*args, **kwargs)
            started.append(thread)
            return thread

        with patch("hebrewscribe.ui.app.threading.Thread", _record):
            TranscriberApp._start_device_detection(app)
        self.assertEqual(len(started), 1)
        self.assertTrue(started[0].daemon, "the probe would outlive the window")
        started[0].join(timeout=60)
        self.assertFalse(started[0].is_alive())
        self.assertEqual(app.posted, ["device_probe_ready"])

    def test_the_answer_is_composed_when_that_event_arrives(self):
        import ast
        source = Path(__file__).resolve().parent.parent.parent / "hebrewscribe" / "ui" / "app.py"
        handler = _StartupSource._function(
            ast.parse(source.read_text(encoding="utf-8")),
            "TranscriberApp", "_handle_event")
        kinds = {node.value for node in ast.walk(handler)
                 if isinstance(node, ast.Constant) and isinstance(node.value, str)}
        self.assertIn("device_probe_ready", kinds)


class TestEveryButtonAnswersToTheKeyboard(unittest.TestCase):
    """A button nothing can focus is a button a keyboard cannot press.

    Every functional control in this window is built by one factory, so the
    keyboard route is decided in one place. It was switched off there, which
    left no way to add a file, remove one, pause a run or close the settings
    window without a mouse.
    """

    @staticmethod
    def _built(**kwargs):
        """The keyword arguments _make_button hands to the real widget."""
        import hebrewscribe.ui.app as app_mod

        recorded = {}

        class _Recorder:
            def __init__(self, parent, **kw):
                recorded.update(kw)

            def bind(self, *_a, **_k):
                pass

            def configure(self, **_k):
                pass

        host = types.SimpleNamespace(
            _BTN_STYLES=TranscriberApp._BTN_STYLES,
            FONT_BUTTON=("Segoe UI", 10),
            _dpi_scale=1.0,
        )
        with patch.object(app_mod.tk, "Button", _Recorder):
            TranscriberApp._make_button(host, None, "Add files",
                                        lambda: None, **kwargs)
        return recorded

    def test_a_button_takes_focus(self):
        self.assertEqual(self._built().get("takefocus"), 1)

    def test_a_focused_button_can_be_seen_to_be_focused(self):
        """Reachable and invisible is not reachable. The ring is drawn in the
        accent colour against the window's own ground."""
        built = self._built()
        self.assertGreaterEqual(built.get("highlightthickness", 0), 1)
        self.assertTrue(built.get("highlightcolor"))

    def test_a_caller_can_still_decide_otherwise(self):
        self.assertEqual(self._built(takefocus=0).get("takefocus"), 0)


class TestAButtonHoversInTheColoursItWearsNow(unittest.TestCase):
    """A button whose variant changes hovers, and settles, in the new one.

    The toolbar's Add files carries the accent while the queue is empty, so
    its colours are decided after it is built. The pointer must give that
    accent back on the way out.
    """

    class _Host:
        _BTN_STYLES = TranscriberApp._BTN_STYLES
        FONT_BUTTON = ("Segoe UI", 10)
        _dpi_scale = 1.0
        _set_button_enabled = TranscriberApp._set_button_enabled
        _set_button_variant = TranscriberApp._set_button_variant
        _apply_button_icon = TranscriberApp._apply_button_icon
        _make_button = TranscriberApp._make_button

    class _Fake:
        """A widget that remembers what was configured on it."""

        def __init__(self, _parent, **kwargs):
            self._kwargs = dict(kwargs)
            self.bindings = {}

        def bind(self, sequence, func, *_a, **_k):
            self.bindings[sequence] = func

        def configure(self, **kwargs):
            self._kwargs.update(kwargs)

        def cget(self, key):
            return self._kwargs.get(key, "normal")

    def _accent_button(self):
        """Add files as the empty queue leaves it: built plain, then
        restyled as the accent button."""
        import hebrewscribe.ui.app as app_mod

        host = self._Host()
        with patch.object(app_mod.tk, "Button", self._Fake):
            button = host._make_button(None, "Add files", lambda: None)
        host._set_button_variant(button, "primary")
        return button

    def test_the_pointer_leaves_it_in_the_accent_it_now_wears(self):
        primary = TranscriberApp._BTN_STYLES["primary"]
        button = self._accent_button()
        button.bindings["<Enter>"](None)
        self.assertEqual(button.cget("background"), primary["hover_bg"])
        button.bindings["<Leave>"](None)
        self.assertEqual(button.cget("background"), primary["bg"])

    def test_a_disabled_button_is_not_repainted_by_the_pointer(self):
        button = self._accent_button()
        self._Host()._set_button_enabled(button, False)
        disabled = TranscriberApp._BTN_STYLES["primary"]["disabled_bg"]
        button.bindings["<Enter>"](None)
        self.assertEqual(button.cget("background"), disabled)
        button.bindings["<Leave>"](None)
        self.assertEqual(button.cget("background"), disabled)


class TestAnIconIsReadableOnTheButtonItSitsOn(unittest.TestCase):
    """A filled button carries white text, and its icon is white with it.

    The dark rendering measures 1.3:1 against the accent - present, and not
    readable. The white one measures 5.8:1.
    """

    ICON_DIR = Path(hebrewscribe.ui.icons.__file__).parent

    @staticmethod
    def _asked_for(variant):
        """The icon name a button of this variant loads."""
        import hebrewscribe.ui.app as app_mod

        asked = []

        class _Button:
            def __init__(self, _parent, **kwargs):
                self._kwargs = dict(kwargs)

            def bind(self, *_a, **_k):
                pass

            def configure(self, **kwargs):
                self._kwargs.update(kwargs)

            def cget(self, key):
                return self._kwargs.get(key, "")

        def _load(name, _scale):
            asked.append(name)
            return object()

        host = types.SimpleNamespace(
            _BTN_STYLES=TranscriberApp._BTN_STYLES,
            FONT_BUTTON=("Segoe UI", 10),
            _dpi_scale=1.0,
        )
        host._apply_button_icon = types.MethodType(
            TranscriberApp._apply_button_icon, host)
        with patch.object(app_mod.tk, "Button", _Button):
            with patch.object(app_mod, "load_icon", _load):
                TranscriberApp._make_button(
                    host, None, "Add files", lambda: None,
                    variant=variant, icon_name="add-file")
        return asked

    def test_a_filled_button_asks_for_the_white_rendering(self):
        self.assertEqual(self._asked_for("primary"), ["add-file-white"])

    def test_every_other_button_asks_for_the_dark_one(self):
        self.assertEqual(self._asked_for("secondary"), ["add-file"])

    def test_the_white_rendering_exists_at_every_scale_the_dark_one_has(self):
        """A variant with no rendering shows no icon, so a missing file here
        is the accent button losing its icon on that display."""
        dark = sorted(p.name for p in self.ICON_DIR.glob("add-file_*.png"))
        self.assertTrue(dark)
        for name in dark:
            white = name.replace("add-file_", "add-file-white_")
            self.assertTrue((self.ICON_DIR / white).exists(),
                            f"{white} is missing beside {name}")


class _CallOrder:
    """A stand-in window that records the order it is asked to do things."""

    def __init__(self, calls, req=(400, 300)):
        self.calls = calls
        self._req = req

    def __getattr__(self, name):
        def record(*args, **kwargs):
            self.calls.append(name)
            return None
        return record

    def winfo_reqwidth(self):
        self.calls.append("winfo_reqwidth")
        return self._req[0]

    def winfo_reqheight(self):
        self.calls.append("winfo_reqheight")
        return self._req[1]

    def winfo_width(self):
        raise AssertionError("a window that has not been shown has no width")

    def winfo_height(self):
        raise AssertionError("a window that has not been shown has no height")


class TestADialogArrivesInPlace(unittest.TestCase):
    """A dialog reaches the screen once, already positioned.

    A window mapped first and moved afterwards shows for a frame wherever
    the window manager first put it.
    """

    def _centre(self, dlg):
        app = types.SimpleNamespace(
            winfo_x=lambda: 100, winfo_y=lambda: 100,
            winfo_width=lambda: 1000, winfo_height=lambda: 800,
            winfo_screenwidth=lambda: 1920, winfo_screenheight=lambda: 1080)
        TranscriberApp._center_dialog(app, dlg)

    def test_the_position_is_set_before_the_window_is_shown(self):
        calls = []
        self._centre(_CallOrder(calls))
        self.assertLess(calls.index("withdraw"), calls.index("geometry"))
        self.assertLess(calls.index("geometry"), calls.index("deiconify"))

    def test_the_size_comes_from_what_the_content_asks_for(self):
        placed = []

        class _Dialog(_CallOrder):
            def geometry(self, spec):
                self.calls.append("geometry")
                placed.append(spec)

        self._centre(_Dialog([]))
        self.assertEqual(placed, ["+400+350"])

    def test_the_settings_window_is_placed_before_it_is_shown(self):
        calls = []

        class _App:
            _adv_dialog = _CallOrder(calls)

            def _recording_active(self):
                return False

            def _update_model_dir_button_state(self):
                pass

            def _size_advanced_dialog(self, recenter):
                calls.append("_size_advanced_dialog")

        TranscriberApp._open_advanced_dialog(_App())
        self.assertLess(calls.index("_size_advanced_dialog"),
                        calls.index("deiconify"))


class _WindowSource(_StartupSource):
    """Base for the checks that read every window-building method."""

    def _methods_calling(self, name):
        """Each method of TranscriberApp that calls *name*, by name."""
        found = {}
        for node in self.ast.walk(self.tree):
            if isinstance(node, self.ast.FunctionDef):
                calls = self._self_calls(node, name)
                if calls:
                    found[node.name] = (node, calls)
        return found

    def _shows_a_window(self, func):
        """The lines where *func* puts a window of its own on screen."""
        return (self._self_calls(func, "_center_dialog")
                + self._self_calls(func, "deiconify"))


class TestAWindowIsHiddenBeforeItGetsItsIcon(_WindowSource):
    """Setting a window's icon is what first puts it on screen, at Tk's own
    default size and wherever the window manager chooses. Every window is
    held back above that line, and shown once it is built and placed."""

    def test_every_window_withdraws_before_it_sets_its_icon(self):
        icons = self._methods_calling("iconbitmap")
        self.assertTrue(icons, "app.py sets no window icon at all")
        for method, (func, calls) in icons.items():
            hides = self._self_calls(func, "withdraw")
            self.assertTrue(hides, f"{method} sets an icon on a shown window")
            self.assertLess(min(h.lineno for h in hides),
                            min(c.lineno for c in calls),
                            f"{method} sets its icon before hiding the window")


class TestAModalGrabsOnceItIsOnScreen(_WindowSource):
    """A grab belongs on a window the user can see."""

    def test_a_dialog_that_grabs_does_so_after_it_is_placed(self):
        checked = []
        for method, (func, grabs) in self._methods_calling("grab_set").items():
            shown = self._shows_a_window(func)
            if not shown:
                # A grab taken on a window this method did not open — its
                # owner decides when that window reaches the screen.
                continue
            checked.append(method)
            self.assertGreater(min(g.lineno for g in grabs),
                               max(c.lineno for c in shown),
                               f"{method} grabs before the window is shown")
        self.assertTrue(checked, "no dialog opens a window and grabs it")


class TestATooltipArrivesInPlace(unittest.TestCase):
    """A tip is placed before it is shown.

    Measuring the tip is what puts its window on screen, so a tip measured
    while visible appears at the corner of the display and jumps.
    """

    def setUp(self):
        import ast
        source = (Path(__file__).resolve().parent.parent.parent
                  / "hebrewscribe" / "ui" / "widgets.py")
        tree = ast.parse(source.read_text(encoding="utf-8"))
        self.ast = ast
        self.show = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "_show")

    def _lines(self, name):
        return [node.lineno for node in self.ast.walk(self.show)
                if isinstance(node, self.ast.Call)
                and isinstance(node.func, self.ast.Attribute)
                and node.func.attr == name]

    def test_it_is_hidden_before_it_is_measured(self):
        self.assertLess(min(self._lines("withdraw")),
                        min(self._lines("update_idletasks")))

    def test_it_is_shown_once_it_has_its_position(self):
        self.assertGreater(min(self._lines("deiconify")),
                           max(self._lines("wm_geometry")))
