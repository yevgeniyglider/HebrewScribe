"""The result card: what the run produced, once it is over.

It reads the same state the plan card does, so where the transcripts went
is described in one vocabulary; the amber strip names the file the run
could not transcribe.
"""

import unittest
from pathlib import Path

from hebrewscribe.core.session import CANCELLED, DONE, FAILED, QUEUED
from hebrewscribe.ui import presenter
from hebrewscribe.ui.app import TranscriberApp
from tests.helpers import install_file_queue


class _Var:
    def __init__(self, value=""):
        self._value = value

    def get(self):
        return self._value

    def set(self, value):
        self._value = value


class ResultHarness:
    """What _show_result_card composes its lines from."""

    _failed_paths = TranscriberApp._failed_paths
    _count_by_status = TranscriberApp._count_by_status
    _plan_row_values = TranscriberApp._plan_row_values
    _output_is_beside_audio = TranscriberApp._output_is_beside_audio
    _speakers_within_menu = TranscriberApp._speakers_within_menu

    def __init__(self, statuses, output_dir=""):
        paths = list(statuses)
        install_file_queue(self, paths, dict(statuses))
        self.language_var = _Var("he")
        self.task_var = _Var("transcribe")
        self.speed_preset_var = _Var("quality")
        self.diarize_var = _Var(False)
        self.num_speakers_var = _Var("0")
        self.format_vars = {f: _Var(f in ("txt", "srt"))
                            for f in ("txt", "srt", "json")}
        self.output_dir_var = _Var(output_dir)
        self.model_var = _Var("★ turbo [local] — Hebrew · 1.6 GB")

    def lines(self, done, ended_early):
        """The three strings the card would show."""
        rows = dict(self._plan_row_values())
        not_started = self._count_by_status()[QUEUED]
        return (
            presenter.result_headline(done, ended_early),
            presenter.result_detail(rows["Save to"], rows["Save as"],
                                    not_started,
                                    self._output_is_beside_audio(), done),
            presenter.failure_strip(
                [Path(p).name for p in self._failed_paths()]),
        )


class TestWhatTheCardSays(unittest.TestCase):
    def _finished(self):
        audio = str(Path("/audio"))
        return ResultHarness(
            {str(Path("/audio/meeting.wav")): DONE,
             str(Path("/audio/interview.wav")): DONE,
             str(Path("/audio/voice_memo.wav")): FAILED},
            output_dir=audio)

    def test_a_finished_run_names_what_it_produced(self):
        headline, detail, strip = self._finished().lines(2, False)
        self.assertEqual(headline, "2 transcripts ready")
        self.assertEqual(detail,
                         "Saved next to the audio as Text and Subtitles.")

    def test_the_strip_names_the_file_not_its_path(self):
        _headline, _detail, strip = self._finished().lines(2, False)
        self.assertEqual(strip, "voice_memo.wav could not be transcribed.")

    def test_a_run_that_stopped_says_what_is_left(self):
        h = ResultHarness(
            {str(Path("/audio/a.wav")): DONE,
             str(Path("/audio/b.wav")): QUEUED,
             str(Path("/audio/c.wav")): QUEUED},
            output_dir=str(Path("/audio")))
        headline, detail, strip = h.lines(1, True)
        self.assertEqual(headline, "Stopped — 1 transcript ready")
        self.assertEqual(detail,
                         "Saved next to the audio as Text and Subtitles. "
                         "2 files were not started. Start again to carry "
                         "on with them.")
        self.assertEqual(strip, "")

    def test_nothing_failed_leaves_the_strip_empty(self):
        h = ResultHarness({str(Path("/audio/a.wav")): DONE},
                          output_dir=str(Path("/audio")))
        self.assertEqual(h.lines(1, False)[2], "")

    def test_a_chosen_folder_is_named_the_way_the_plan_names_it(self):
        h = ResultHarness({str(Path("/audio/a.wav")): DONE},
                          output_dir=str(Path("/elsewhere/Transcripts")))
        self.assertEqual(h.lines(1, False)[1],
                         "Saved to “Transcripts” as Text and Subtitles.")

    def test_a_cancelled_file_is_not_one_that_was_not_started(self):
        """Board S7 counts three Waiting files as not started and leaves the
        cancelled one out of that number."""
        h = ResultHarness(
            {str(Path("/audio/a.wav")): DONE,
             str(Path("/audio/b.wav")): CANCELLED,
             str(Path("/audio/c.wav")): QUEUED,
             str(Path("/audio/d.wav")): QUEUED,
             str(Path("/audio/e.wav")): QUEUED},
            output_dir=str(Path("/audio")))
        self.assertEqual(h.lines(1, True)[1],
                         "Saved next to the audio as Text and Subtitles. "
                         "3 files were not started. Start again to carry "
                         "on with them.")


class TestShowingWhatTheRunWrote(unittest.TestCase):
    """"Show in folder" opens what this run produced.

    The queue outlives a run: rows from an earlier one keep the
    transcripts they wrote, and "Save to" can have been changed between
    the two — so the file this run finished last is what the card offers,
    and it is in the folder the card names.
    """

    class _Harness:
        _show_run_outputs = TranscriberApp._show_run_outputs

        def __init__(self, outputs, last_finished=None):
            install_file_queue(self, list(outputs), {})
            self.file_outputs = {k: v for k, v in outputs.items() if v}
            self._last_finished_file_path = last_finished
            self.shown = []
            self.opened_folder = False

        def _show_transcripts(self, path_str):
            self.shown.append(path_str)

        def open_output_folder(self):
            self.opened_folder = True

    def test_it_opens_what_this_run_finished(self):
        h = self._Harness({"a.wav": ["/first/a.txt"],
                           "b.wav": ["/second/b.txt"]},
                          last_finished="b.wav")
        h._show_run_outputs()
        self.assertEqual(h.shown, ["b.wav"])
        self.assertFalse(h.opened_folder)

    def test_an_earlier_runs_transcripts_are_not_offered_as_this_ones(self):
        h = self._Harness({"a.wav": ["/first/a.txt"], "b.wav": []},
                          last_finished=None)
        h._show_run_outputs()
        self.assertEqual(h.shown, [])
        self.assertTrue(h.opened_folder)

    def test_a_run_that_wrote_nothing_opens_the_folder(self):
        h = self._Harness({"a.wav": []}, last_finished="a.wav")
        h._show_run_outputs()
        self.assertEqual(h.shown, [])
        self.assertTrue(h.opened_folder)


class TestTheTextStaysOnScreen(unittest.TestCase):
    """A run that ends on a file which produced nothing must not leave the
    panel blank: the transcripts the run did produce are what a returning
    user came back for."""

    class _Harness:
        _last_transcript_path = TranscriberApp._last_transcript_path
        _keep_a_transcript_on_screen = \
            TranscriberApp._keep_a_transcript_on_screen

        def __init__(self, previews, has_content):
            install_file_queue(self, list(previews), {})
            self.file_previews = {k: v for k, v in previews.items() if v}
            self._preview_has_content = has_content
            self.opened = []

        def _open_transcript(self, path_str):
            self.opened.append(path_str)

    def test_a_blank_panel_falls_back_to_the_last_file_with_text(self):
        h = self._Harness({"a.wav": [("one\n", None)],
                           "b.wav": [("two\n", None)],
                           "c.wav": []}, has_content=False)
        h._keep_a_transcript_on_screen()
        self.assertEqual(h.opened, ["b.wav"])

    def test_a_panel_that_already_holds_text_is_left_alone(self):
        h = self._Harness({"a.wav": [("one\n", None)]}, has_content=True)
        h._keep_a_transcript_on_screen()
        self.assertEqual(h.opened, [])

    def test_a_run_that_produced_nothing_opens_nothing(self):
        h = self._Harness({"a.wav": [], "b.wav": []}, has_content=False)
        h._keep_a_transcript_on_screen()
        self.assertEqual(h.opened, [])


if __name__ == "__main__":
    unittest.main()
