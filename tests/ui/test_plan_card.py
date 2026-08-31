"""The plan card: what a Start would do, stated before it is pressed.

Every row reads the same tk var the Settings dialog drives, so the card and
the dialog can only agree; the wording itself lives in the presenter.
"""

import unittest
from pathlib import Path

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


class PlanHarness:
    """The parts of TranscriberApp the plan card reads."""

    _plan_row_values = TranscriberApp._plan_row_values
    _plan_readiness_line = TranscriberApp._plan_readiness_line
    _model_is_ready = TranscriberApp._model_is_ready
    _plan_subtitle = TranscriberApp._plan_subtitle
    _startable_paths = TranscriberApp._startable_paths
    _known_audio_total = TranscriberApp._known_audio_total
    _batch_duration_str = TranscriberApp._batch_duration_str
    _estimate_output_size_str = TranscriberApp._estimate_output_size_str
    _output_is_beside_audio = TranscriberApp._output_is_beside_audio
    _speakers_within_menu = TranscriberApp._speakers_within_menu

    def __init__(self, paths=(), durations=None, language="he",
                 preset="quality", diarize=False, speakers=0,
                 formats=("txt", "srt"), task="transcribe",
                 output_dir="", model="★ ivrit-ai turbo v3 [local] — Hebrew · 1.6 GB",
                 source="local"):
        install_file_queue(self, paths, {p: "queued" for p in paths})
        self.file_durations = dict(durations or {})
        self.language_var = _Var(language)
        self.task_var = _Var(task)
        self.speed_preset_var = _Var(preset)
        self.diarize_var = _Var(diarize)
        self.num_speakers_var = _Var(str(speakers))
        self.format_vars = {f: _Var(f in formats)
                            for f in ("txt", "srt", "json")}
        self.output_dir_var = _Var(output_dir)
        self.model_var = _Var(model)
        # Where the offered model comes from is recorded beside the label,
        # as the model list records it — never read back off the label.
        self.model_sources = {model: source} if model else {}

    def values(self):
        return dict(self._plan_row_values())


class TestTheRowsReadTheLiveSettings(unittest.TestCase):
    def test_the_row_order_is_the_design_s(self):
        h = PlanHarness()
        self.assertEqual([label for label, _ in h._plan_row_values()],
                         ["Language", "Accuracy", "Speakers", "Save as",
                          "Save to"])

    def test_the_language_row_shows_the_display_name(self):
        self.assertEqual(PlanHarness(language="he").values()["Language"],
                         "Hebrew")
        self.assertEqual(PlanHarness(language="en").values()["Language"],
                         "English")

    def test_the_language_row_names_a_translated_transcript(self):
        """Translation is a fact about the language the run produces, so the
        row that names the language names it too."""
        h = PlanHarness(language="he", task="translate")
        self.assertEqual(h.values()["Language"],
                         "Hebrew, translated to English")

    def test_the_accuracy_row_follows_the_preset(self):
        self.assertEqual(PlanHarness(preset="fast").values()["Accuracy"],
                         presenter.accuracy_row("fast"))

    def test_the_speakers_row_follows_the_toggle(self):
        self.assertEqual(PlanHarness(diarize=True).values()["Speakers"],
                         presenter.speakers_row(True))
        self.assertEqual(PlanHarness(diarize=False).values()["Speakers"],
                         presenter.speakers_row(False))

    def test_the_speakers_row_names_a_chosen_count(self):
        self.assertEqual(
            PlanHarness(diarize=True, speakers=3).values()["Speakers"],
            presenter.speakers_row(True, 3))

    def test_a_count_behind_an_unlabelled_run_is_not_stated(self):
        """The stored count survives the run that ignores it; the row that
        says nobody is labelled must not read as though it does."""
        self.assertEqual(
            PlanHarness(diarize=False, speakers=3).values()["Speakers"],
            presenter.speakers_row(False))

    def test_the_save_as_row_follows_the_formats(self):
        self.assertEqual(PlanHarness(formats=("txt",)).values()["Save as"],
                         "Text")
        self.assertEqual(
            PlanHarness(formats=("txt", "srt", "json")).values()["Save as"],
            "Text, Subtitles and Data")


class TestWhereTheTranscriptsGo(unittest.TestCase):
    """The output folder reads as "next to the audio" only when it is."""

    def test_the_default_folder_is_where_the_audio_is(self):
        h = PlanHarness(paths=[str(Path("/audio/a.wav")),
                               str(Path("/audio/b.wav"))],
                        output_dir=str(Path("/audio")))
        self.assertEqual(h.values()["Save to"], "Next to the audio")

    def test_a_chosen_folder_is_named(self):
        h = PlanHarness(paths=[str(Path("/audio/a.wav"))],
                        output_dir=str(Path("/work/Transcripts")))
        self.assertEqual(h.values()["Save to"], "Transcripts")

    def test_one_file_from_elsewhere_names_the_folder(self):
        h = PlanHarness(paths=[str(Path("/audio/a.wav")),
                               str(Path("/other/b.wav"))],
                        output_dir=str(Path("/audio")))
        self.assertEqual(h.values()["Save to"], "audio")

    def test_no_folder_asks_for_one(self):
        self.assertEqual(PlanHarness().values()["Save to"], "Choose a folder")


class TestTheReadinessLine(unittest.TestCase):
    def test_a_model_already_here(self):
        h = PlanHarness(model="★ ivrit-ai turbo v3 [local] — Hebrew · 1.6 GB")
        self.assertEqual(h._plan_readiness_line(),
                         "The Hebrew model is ready on this computer.")

    def test_a_model_that_has_to_be_fetched(self):
        h = PlanHarness(model="★ ivrit-ai turbo v3 [hub] — Hebrew · 1.6 GB",
                        source="hub")
        self.assertEqual(h._plan_readiness_line(),
                         "The Hebrew model downloads 1.6 GB on first use.")

    def test_no_model_for_the_language(self):
        h = PlanHarness(model="")
        self.assertIn("Hebrew", h._plan_readiness_line())


class TestWhatTheLineIsPaintedIn(unittest.TestCase):
    """The line is green only where it says the model is already here.
    Anything a user has to act on is stated in the ordinary colour."""

    def test_a_model_already_here_reads_as_ready(self):
        h = PlanHarness(model="★ ivrit-ai turbo v3 [local] — Hebrew · 1.6 GB")
        self.assertTrue(h._model_is_ready())

    def test_a_model_still_to_download_does_not(self):
        h = PlanHarness(model="★ ivrit-ai turbo v3 [hub] — Hebrew · 1.6 GB",
                        source="hub")
        self.assertFalse(h._model_is_ready())

    def test_no_model_at_all_does_not(self):
        self.assertFalse(PlanHarness(model="")._model_is_ready())


class TestTheSubtitle(unittest.TestCase):
    def test_an_empty_queue_says_what_start_would_do(self):
        self.assertEqual(PlanHarness()._plan_subtitle(),
                         presenter.plan_subtitle(0))

    def test_a_full_queue_counts_its_audio(self):
        h = PlanHarness(paths=["a.wav", "b.wav"],
                        durations={"a.wav": 60.0, "b.wav": 90.0})
        self.assertEqual(h._plan_subtitle(), "2 files · 02:30 of audio")

    def test_a_part_measured_queue_marks_the_total(self):
        h = PlanHarness(paths=["a.wav", "b.wav"], durations={"a.wav": 60.0})
        self.assertEqual(h._plan_subtitle(), "2 files · 01:00+ of audio")

    def test_a_queue_with_no_lengths_yet_just_counts(self):
        h = PlanHarness(paths=["a.wav"])
        self.assertEqual(h._plan_subtitle(), "1 file")


class TestTheQueueSummaryFigures(unittest.TestCase):
    """The duration and size the summary line states.

    Both read the same partly-probed total as the subtitle and mark it the
    same way, so all three lines on screen agree about how much is known.
    """

    def test_a_measured_queue_states_its_audio_and_size(self):
        h = PlanHarness(paths=["a.wav", "b.wav"],
                        durations={"a.wav": 60.0, "b.wav": 90.0},
                        formats=("txt",))
        self.assertEqual(h._batch_duration_str(), "02:30 audio")
        self.assertEqual(h._estimate_output_size_str(), "~2 KB")

    def test_a_part_measured_queue_marks_both_figures(self):
        h = PlanHarness(paths=["a.wav", "b.wav"],
                        durations={"a.wav": 60.0}, formats=("txt",))
        self.assertEqual(h._batch_duration_str(), "01:00+ audio")
        self.assertEqual(h._estimate_output_size_str(), "~720+ B")

    def test_a_queue_with_no_lengths_yet_states_neither(self):
        h = PlanHarness(paths=["a.wav"], formats=("txt",))
        self.assertEqual(h._batch_duration_str(), "")
        self.assertEqual(h._estimate_output_size_str(), "")

    def test_no_chosen_format_states_no_size(self):
        h = PlanHarness(paths=["a.wav"], durations={"a.wav": 60.0},
                        formats=())
        self.assertEqual(h._estimate_output_size_str(), "")


class SummaryHarness:
    """What the queue summary reads, and the card it hands on to."""

    update_overall_summary = TranscriberApp.update_overall_summary
    _count_by_status = TranscriberApp._count_by_status
    _known_audio_total = TranscriberApp._known_audio_total
    _batch_duration_str = TranscriberApp._batch_duration_str
    _estimate_output_size_str = TranscriberApp._estimate_output_size_str

    def __init__(self, paths=(), durations=None, formats=("txt",)):
        install_file_queue(self, paths, {p: "queued" for p in paths})
        self.file_durations = dict(durations or {})
        self.format_vars = {f: _Var(f in formats)
                            for f in ("txt", "srt", "json")}
        self.overall_summary_var = _Var("")
        self.refreshes = 0

    def _check_readiness(self):
        pass

    def _refresh_plan_card(self):
        self.refreshes += 1


class TestTheCardFollowsTheQueue(unittest.TestCase):
    """The card states what a Start would take on, so it is re-read every
    time the queue summary is — an emptied queue included, which is the one
    the card would otherwise go on describing.
    """

    def test_a_queue_with_files_refreshes_the_card(self):
        h = SummaryHarness(paths=["a.wav"], durations={"a.wav": 11.0})
        h.update_overall_summary()
        self.assertEqual(h.refreshes, 1)

    def test_an_emptied_queue_refreshes_the_card(self):
        h = SummaryHarness(paths=["a.wav"], durations={"a.wav": 11.0})
        h.update_overall_summary()
        h._queue.clear()
        h.file_durations.clear()
        h.update_overall_summary()
        self.assertEqual(h.refreshes, 2)
        self.assertEqual(h.overall_summary_var.get(), "0 files queued")


class _Label:
    """A label that keeps the last thing it was asked to show."""

    def __init__(self):
        self.text = ""
        self.foreground = ""

    def configure(self, **kw):
        self.text = kw.get("text", self.text)
        self.foreground = kw.get("foreground", self.foreground)


class _Packed:
    @staticmethod
    def winfo_manager():
        return "pack"


class _NotPacked:
    @staticmethod
    def winfo_manager():
        return ""


class ReadinessLineHarness(PlanHarness):
    """The plan card and the readiness check, wired the way the app wires
    them: one method decides whether Start can be pressed, and the card
    states that decision beside the button."""

    _check_readiness = TranscriberApp._check_readiness
    _refresh_plan_card = TranscriberApp._refresh_plan_card
    _run_active = TranscriberApp._run_active
    _recording_active = TranscriberApp._recording_active
    CLR_SUCCESS_FG = "#166534"

    def __init__(self, **kw):
        super().__init__(**kw)
        self.model_map = {self.model_var.get(): "ivrit-ai/whisper-turbo-ct2"}
        self.beam_size_var = _Var("5")
        self.batch_size_var = _Var("0")
        self.num_speakers_var = _Var("0")
        self.readiness_var = _Var("")
        self.start_button = object()
        self.enabled = None
        self._run_locked = False
        self._recording_locked = False
        self._recorder = None
        self.worker_thread = None
        self._plan_readiness_label = _Label()
        self._plan_card = _Packed()
        self._result_card_edge = _NotPacked()
        self._run_subtitle = _Label()
        self._outcome_subtitle = ""
        self._chip_parts = {}

    def _set_button_enabled(self, _button, enabled):
        self.enabled = enabled

    def line(self):
        self._check_readiness()
        return self._plan_readiness_label.text


def _ready_harness(**kw):
    """A harness with nothing holding Start back."""
    return ReadinessLineHarness(paths=["a.wav"],
                                output_dir=str(Path("/work/out")), **kw)


class TestTheLineSaysWhyStartIsDisabled(unittest.TestCase):
    """Start is disabled for a beam size of 0, a batch size of -1, a missing
    engine and more. Whichever it is, the line beside the button names it —
    a model already downloaded is not a reason a run can begin."""

    def test_a_beam_size_of_zero_is_named(self):
        h = _ready_harness()
        h.beam_size_var.set("0")
        self.assertEqual(h.line(), "Beam size must be >= 1")
        self.assertIs(h.enabled, False)

    def test_a_beam_size_that_is_not_a_number_is_named(self):
        h = _ready_harness()
        h.beam_size_var.set("five")
        self.assertEqual(h.line(), "Beam size must be an integer")

    def test_a_negative_batch_size_is_named(self):
        h = _ready_harness()
        h.batch_size_var.set("-1")
        self.assertEqual(h.line(), "Batch size must be >= 0")

    def test_a_missing_engine_is_named(self):
        h = _ready_harness()
        h._no_engine_installed = True
        self.assertIn("No transcription engine installed", h.line())

    def test_an_empty_queue_is_named(self):
        h = ReadinessLineHarness(output_dir=str(Path("/work/out")))
        self.assertEqual(h.line(), "No audio files added")

    def test_every_problem_is_named_at_once(self):
        h = _ready_harness()
        h.beam_size_var.set("0")
        h.batch_size_var.set("-1")
        line = h.line()
        self.assertIn("Beam size must be >= 1", line)
        self.assertIn("Batch size must be >= 0", line)

    def test_correcting_it_gives_the_model_line_back(self):
        h = _ready_harness()
        h.beam_size_var.set("0")
        h.line()
        h.beam_size_var.set("5")
        self.assertEqual(h.line(),
                         "The Hebrew model is ready on this computer.")
        self.assertIs(h.enabled, True)

    def test_only_a_run_that_could_start_reads_as_ready(self):
        h = _ready_harness()
        self.assertEqual(h._plan_readiness_label.foreground, "")
        h.line()
        self.assertEqual(h._plan_readiness_label.foreground,
                         h.CLR_SUCCESS_FG)
        h.beam_size_var.set("0")
        h.line()
        self.assertNotEqual(h._plan_readiness_label.foreground,
                            h.CLR_SUCCESS_FG)


class TestTheLineAboveThePanel(unittest.TestCase):
    """The line names what the panel leads with. Dictation writes its own
    line there, so the run's line has to be put back when the dictation
    pane is done with — not merely left alone."""

    def test_the_plan_names_what_a_start_would_take_on(self):
        h = _ready_harness()
        h._outcome_subtitle = "1 file of 1 transcribed"
        h._check_readiness()
        self.assertEqual(h._run_subtitle.text, h._plan_subtitle())

    def test_a_finished_run_keeps_its_own_line(self):
        h = _ready_harness()
        h._outcome_subtitle = "1 file of 1 transcribed"
        h._result_card_edge = _Packed()
        h._run_subtitle.configure(text="Live speech-to-text")
        h._check_readiness()
        self.assertEqual(h._run_subtitle.text, "1 file of 1 transcribed")


class TestTheHeldControlsAreNotDescribedAway(unittest.TestCase):
    """A run and a dictation each hold Start down, and the check returns
    before it can undo them. The card is refreshed inside that check, so it
    is skipped in the same breath."""

    def test_a_running_batch_leaves_the_card_alone(self):
        h = _ready_harness()
        h.line()
        h._run_locked = True
        h.beam_size_var.set("0")
        h._check_readiness()
        self.assertEqual(h._plan_readiness_label.text,
                         "The Hebrew model is ready on this computer.")
        self.assertIs(h.enabled, True)

    def test_a_live_dictation_leaves_the_card_alone(self):
        h = _ready_harness()
        h.line()
        h._recording_locked = True
        h.beam_size_var.set("0")
        h._check_readiness()
        self.assertEqual(h._plan_readiness_label.text,
                         "The Hebrew model is ready on this computer.")
        self.assertIs(h.enabled, True)


if __name__ == "__main__":
    unittest.main()
