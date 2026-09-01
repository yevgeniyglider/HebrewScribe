"""The run card: one file's progress, stated once.

The engine reports the speaker pass and the transcription on their own
scales; the card turns them into the single figure it leads with, the bar
that follows it, and the line under them. A pause restyles the card — it
never moves the figures.
"""

import time
import unittest

from hebrewscribe.ui import presenter
from hebrewscribe.ui.app import TranscriberApp
from hebrewscribe.ui.theme import Colors as C


class _Var:
    def __init__(self, value=""):
        self._value = value

    def get(self):
        return self._value

    def set(self, value):
        self._value = value


class _Bar:
    def __init__(self):
        self._opts = {"value": 0, "maximum": 100, "style": ""}

    def __setitem__(self, key, value):
        self._opts[key] = value

    def __getitem__(self, key):
        return self._opts[key]

    def configure(self, **kw):
        self._opts.update(kw)

    def cget(self, key):
        return self._opts.get(key)


class _Widget:
    def __init__(self):
        self.config = {}

    def configure(self, **kw):
        self.config.update(kw)

    def cget(self, key):
        return self.config.get(key)


class RunCardHarness:
    """The parts of TranscriberApp the run card draws with."""

    _render_run_progress = TranscriberApp._render_run_progress
    _show_run_paused = TranscriberApp._show_run_paused
    _time_left_text = TranscriberApp._time_left_text
    _calibrated_file_remaining_s =         TranscriberApp._calibrated_file_remaining_s
    _hour_takes_all_s = TranscriberApp._hour_takes_all_s
    _phase_group = TranscriberApp._phase_group
    _run_figures = TranscriberApp._run_figures
    _run_details_lines = TranscriberApp._run_details_lines
    _run_details_parts = TranscriberApp._run_details_parts
    _run_audio_total = TranscriberApp._run_audio_total
    _transcribe_wall = TranscriberApp._transcribe_wall
    _hour_takes_s = TranscriberApp._hour_takes_s
    _speaker_share = TranscriberApp._speaker_share
    _stored_hour_takes_s = TranscriberApp._stored_hour_takes_s
    _stored_hour_all_s = TranscriberApp._stored_hour_all_s
    _note_phase = TranscriberApp._note_phase
    _surface_phase = TranscriberApp._surface_phase
    _ETA_WARMUP_TRANSCRIBE = TranscriberApp._ETA_WARMUP_TRANSCRIBE
    _CAL_HOLD_S = TranscriberApp._CAL_HOLD_S
    _batch_remaining_s = TranscriberApp._batch_remaining_s
    _overall_rate = TranscriberApp._overall_rate
    _elapsed = TranscriberApp._elapsed
    CLR_RUNNING_ACCENT = "#2a5cdb"
    CLR_RUNNING_FG = "#1a3a7a"
    CLR_PAUSED_FG = "#92400e"

    def _set_sash_colour(self, colour):
        self.sash_colour = colour

    def _show_pause_or_resume(self, paused, enabled=True):
        self.pair = ("Resume" if paused else "Pause", enabled)

    def _update_banner(self, state, text=""):
        self.banner = (state, text)

    def set_tree_row(self, path_str, status=None):
        self.redrawn.append(path_str)

    def _run_active(self):
        return True

    def __init__(self, diarize=False):
        self._run_diarize = diarize
        self.sash_colour = None
        self.pair = None
        self.redrawn = []
        self._current_file_path = None
        self._run_paused = False
        self._run_pct_var = _Var("")
        self._run_time_left_var = _Var("")
        self._run_stage_var = _Var("")
        self.current_progress = _Bar()
        self.banner = None
        self._run_card_edge = _Widget()
        self._run_pct_label = _Widget()
        self._current_file_pct = 0.0
        self._last_file_eta_s = None
        self._ack_pending = None
        self._current_phase_code = ""
        # Warm-up collapsed to zero: these tests are about the figures the
        # sentences carry, not the settling delay.
        from hebrewscribe.ui.eta import EtaSmoother
        self._hour_takes_smoother = EtaSmoother()
        self._hour_all_smoother = EtaSmoother()
        self._eta_smoother = EtaSmoother()
        self._eta_phase_group = None
        self._last_file_eta = None
        # No measured rates: these tests exercise the pass-scoped path.
        self._cal_rates = {}
        # What the Details sentences read.
        self._batch_audio_done = 0.0
        self._batch_audio_done_current = 0.0
        self._batch_wall_start = 0.0
        self._transcribe_wall_done = 0.0
        self._transcribe_wall_current = 0.0
        self._diarize_wall_done = 0.0
        self._diarize_wall_current = 0.0
        self._last_job_wall = 0.0
        self.file_durations = {}
        self.smoothed = []
        from tests.helpers import install_file_queue, install_session
        install_file_queue(self, [], {})
        install_session(self)

    def _smooth_set_progress(self, bar, target):
        """The animation collapsed to its endpoint: these tests are about
        which figure each bar is asked for, not how it gets there."""
        self.smoothed.append((bar, target))
        bar["value"] = target

    def _asked_of(self, bar):
        return [target for drawn, target in self.smoothed if drawn is bar]

    def _progress(self, phase, percent, eta_seconds=None):
        self._last_file_eta_s = eta_seconds
        self._render_run_progress({"phase": phase, "percent": percent})


class TestTheCardLeadsWithTheFilesPercentage(unittest.TestCase):
    def test_with_speakers_off_it_is_the_transcription(self):
        h = RunCardHarness(diarize=False)
        h._progress("transcribing", 42.0)
        self.assertEqual(h._run_pct_var.get(), "42%")
        self.assertEqual(h.current_progress["value"], 42.0)

    def test_with_speakers_on_the_pass_is_the_figures_first_half(self):
        h = RunCardHarness(diarize=True)
        h._progress("identifying_speakers", 60.0)
        self.assertEqual(h._run_pct_var.get(), "30%")
        self.assertEqual(h.current_progress["value"], 30.0)

    def test_with_speakers_on_transcription_starts_at_half(self):
        h = RunCardHarness(diarize=True)
        h._progress("transcribing", 0.0)
        self.assertEqual(h._run_pct_var.get(), "50%")
        self.assertEqual(h.current_progress["value"], 50.0)

    def test_the_stage_label_follows_the_run_through_its_stages(self):
        h = RunCardHarness(diarize=True)
        h._note_phase("identifying_speakers")
        self.assertEqual(h._run_stage_var.get(), "Identifying speakers")
        self.assertEqual(h.banner, ("running", "Identifying speakers"))
        h._note_phase("transcribing")
        self.assertEqual(h._run_stage_var.get(), "Transcribing")
        self.assertEqual(h.banner, ("running", "Transcribing"))

    def test_the_card_reads_the_run_s_choice_not_the_live_one(self):
        # A user toggling the checkbox mid-run must not re-split the bar.
        h = RunCardHarness(diarize=False)
        h.diarize_var = _Var(True)
        h._progress("transcribing", 40.0)
        self.assertEqual(h._run_pct_var.get(), "40%")

    def test_the_line_under_it_says_how_long_is_left(self):
        h = RunCardHarness()
        h._progress("transcribing", 40.0, eta_seconds=480)
        self.assertEqual(h._run_time_left_var.get(),
                         presenter.time_left_line(presenter.duration_words(480)))

    def test_a_speaker_pass_estimate_is_scoped_to_the_pass(self):
        """Without measured rates the line promises only the pass in
        hand. The phase code is set the way _note_phase sets it before
        any render."""
        h = RunCardHarness(diarize=True)
        h._current_phase_code = "identifying_speakers"
        h._progress("identifying_speakers", 30.0, eta_seconds=300)
        self.assertEqual(h._run_time_left_var.get(),
                         "About 5 minutes left identifying speakers")

    def test_the_handover_retires_the_finished_pass_s_line(self):
        """The next progress event can be seconds away while the new pass
        warms up; "left identifying speakers" must not outlive the pass."""
        h = _DispatchHarness(diarize=True)
        h._current_phase_code = "identifying_speakers"
        h._eta_phase_group = "speaker"
        h._run_time_left_var.set("less than a minute left identifying speakers")
        h._note_phase("transcribing")
        self.assertEqual(h._run_time_left_var.get(),
                         "Measuring how long this will take…")

    def test_preparing_on_a_speaker_run_is_named_as_the_pass(self):
        """The conversion step feeds the speaker pass, so the banner and
        the running row name that pass rather than flashing "Transcribing"
        for the second it takes."""
        h = _DispatchHarness(diarize=True)
        h._current_phase_code = "preparing"
        self.assertEqual(h._surface_phase(), "identifying_speakers")
        h2 = _DispatchHarness(diarize=False)
        h2._current_phase_code = "preparing"
        self.assertEqual(h2._surface_phase(), "preparing")

    def test_an_acknowledgment_in_flight_is_not_talked_over(self):
        """A Pause or Cancel click owns the line until the engine reports;
        the progress events still landing must not rewrite it."""
        h = RunCardHarness()
        h._ack_pending = "pausing"
        h._run_time_left_var.set("Pausing — finishing the current step…")
        h._progress("transcribing", 42.0, eta_seconds=480)
        self.assertEqual(h._run_time_left_var.get(),
                         "Pausing — finishing the current step…")


class TestAPauseRestylesTheCard(unittest.TestCase):
    def test_the_percentage_does_not_move(self):
        h = RunCardHarness()
        h._progress("transcribing", 42.0, eta_seconds=480)
        h._show_run_paused(True)
        self.assertEqual(h._run_pct_var.get(), "42%")
        self.assertEqual(h.current_progress["value"], 42.0)

    def test_the_line_says_what_resuming_would_take(self):
        h = RunCardHarness()
        h._progress("transcribing", 42.0, eta_seconds=480)
        h._show_run_paused(True)
        self.assertEqual(h._run_time_left_var.get(),
                         presenter.time_left_line(presenter.duration_words(480),
                                                  paused=True))

    def test_the_card_turns_amber_and_back(self):
        h = RunCardHarness()
        h._show_run_paused(True)
        self.assertEqual(h._run_card_edge.cget("background"),
                         C.STATUS_PAUSED_RAIL)
        self.assertEqual(h._run_pct_label.cget("foreground"), h.CLR_PAUSED_FG)
        h._show_run_paused(False)
        self.assertEqual(h._run_card_edge.cget("background"),
                         h.CLR_RUNNING_ACCENT)
        self.assertEqual(h._run_pct_label.cget("foreground"),
                         h.CLR_RUNNING_FG)

    def test_the_bar_takes_the_paused_style(self):
        """A bar left blue while frozen reads as work still going on."""
        h = RunCardHarness(diarize=True)
        h._show_run_paused(True)
        self.assertEqual(h.current_progress.cget("style"),
                         "Paused.Horizontal.TProgressbar")
        h._show_run_paused(False)
        self.assertEqual(h.current_progress.cget("style"),
                         "Horizontal.TProgressbar")

    def test_one_of_the_pair_is_shown_not_both(self):
        """The card follows the engine's report, not only the click that
        asked for the pause."""
        h = RunCardHarness()
        h._show_run_paused(True)
        assert h.pair == ("Resume", True)
        h._show_run_paused(False)
        assert h.pair == ("Pause", True)

    def test_a_run_told_to_stop_leaves_neither_able_to_act(self):
        h = RunCardHarness()
        h._session.stop_after_current()
        h._show_run_paused(False)
        assert h.pair == ("Pause", False)

    def test_the_splitter_stays_furniture(self):
        """The grip is a handle, not a status light: a state-tinted tick
        floating in the gutter reads as a stray mark."""
        h = RunCardHarness()
        h._show_run_paused(True)
        self.assertIsNone(h.sash_colour)
        h._show_run_paused(False)
        self.assertIsNone(h.sash_colour)

    def test_the_row_of_the_held_file_is_redrawn(self):
        h = RunCardHarness()
        h._current_file_path = "a.wav"
        h._show_run_paused(True)
        self.assertEqual(h.redrawn, ["a.wav"])

    def test_no_row_is_redrawn_when_no_file_is_in_hand(self):
        h = RunCardHarness()
        h._show_run_paused(True)
        self.assertEqual(h.redrawn, [])


class TestTheDetailsSentences(unittest.TestCase):
    def _harness(self):
        h = RunCardHarness()
        h.file_paths.extend(["a.wav", "b.wav"])
        h.file_status.update({"a.wav": "done", "b.wav": "running"})
        h._run_started_paths.update({"a.wav", "b.wav"})
        h.file_durations.update({"a.wav": 3600.0, "b.wav": 5880.0})
        h._batch_audio_done = 3240.0
        h._current_phase_code = "transcribing"
        h._current_file_path = "b.wav"
        # One hour of audio transcribed in half an hour of transcription
        # wall time, and the headline promises 50 minutes on this file.
        h._transcribe_wall_done = 1620.0
        h._last_file_eta_s = 3000.0
        return h

    def test_it_states_the_run_the_way_the_design_says(self):
        lines = self._harness()._run_details_lines()
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0],
                         "This run: 54 minutes of 2 hours 38 minutes "
                         "of audio transcribed, about 50 minutes to go.")
        self.assertEqual(lines[1], "This computer transcribes an hour of "
                                   "audio in about 30 minutes.")

    def test_the_to_go_figure_is_the_headline_plus_the_queue(self):
        """One source of truth: the card's headline estimate, plus the
        waiting files estimated at the run's own rate — never a second
        estimator that can contradict the first."""
        h = self._harness()
        h.file_paths.append("c.wav")
        h.file_status["c.wav"] = "queued"
        h.file_durations["c.wav"] = 3600.0
        # The run's overall rate so far: 3240 s of audio in 1620 s of
        # transcription and 810 s of speaker pass = 4/3 audio-s per s.
        h._diarize_wall_done = 810.0
        lines = h._run_details_lines()
        # 3000 s for this file + 3600 / (4/3) = 2700 s for the queue.
        self.assertIn("about 1 hour 35 minutes to go",
                      lines[0])

    def test_the_speaker_pass_states_what_it_knows(self):
        """No transcription figures exist yet, and none are pretended:
        the pass names itself and the file's length instead, and the
        "to go" claim waits for transcription."""
        h = RunCardHarness()
        h.file_paths.append("a.wav")
        h.file_status["a.wav"] = "running"
        h.file_durations["a.wav"] = 846.0
        h._current_phase_code = "identifying_speakers"
        h._current_file_path = "a.wav"
        h._last_file_eta_s = 300.0  # the pass's own estimate
        lines = h._run_details_lines()
        self.assertEqual(lines, ["This file: 14 minutes of audio. "
                                 "Identifying the speakers — the first of "
                                 "two passes.",
                                 "Measuring this computer’s pace…"])

    def test_measured_rates_let_the_card_promise_the_whole_file(self):
        """With this machine's pace on record, the headline states the
        file rather than the pass — from the moment Start is pressed."""
        h = RunCardHarness(diarize=True)
        h.file_paths.append("a.wav")
        h.file_status["a.wav"] = "queued"
        h._run_started_paths.add("a.wav")
        h.file_durations["a.wav"] = 846.0
        # 2.4 audio-seconds per second identifying, 2.7 transcribing:
        # 352 s + 313 s ≈ 11 minutes for the whole file.
        h._cal_rates = {"diarize": 2.4, "transcribe": 2.7}
        # Before the first file: both passes still owed.
        self.assertAlmostEqual(h._calibrated_file_remaining_s(),
                               846.0 / 2.4 + 846.0 / 2.7, places=1)
        self.assertEqual(h._time_left_text(),
                         "About 11 minutes left on this file")
        # Early in the speaker pass the promise holds: a low first
        # estimate must not drag a calibrated figure down.
        h._current_file_path = "a.wav"
        h._current_phase_code = "identifying_speakers"
        h._last_file_eta_s = 200.0
        self.assertAlmostEqual(h._calibrated_file_remaining_s(),
                               846.0 / 2.4 + 846.0 / 2.7, places=1)
        # A genuine slip raises it even early: only drops are gated.
        h._last_file_eta_s = 400.0
        self.assertAlmostEqual(h._calibrated_file_remaining_s(),
                               400.0 + 846.0 / 2.7, places=1)
        # Past the gate the engine's own estimate leads its half.
        h._last_file_eta_s = 200.0
        h._diarize_wall_current = 90.0
        self.assertAlmostEqual(h._calibrated_file_remaining_s(),
                               200.0 + 846.0 / 2.7, places=1)
        # Transcribing with no engine estimate yet: measured pace, less
        # what this pass has already worked.
        h._current_phase_code = "transcribing"
        h._last_file_eta_s = None
        h._transcribe_wall_current = 100.0
        self.assertAlmostEqual(h._calibrated_file_remaining_s(),
                               846.0 / 2.7 - 100.0, places=1)

    def test_the_pipeline_pace_counts_each_pass_over_its_own_audio(self):
        """Mid-transcription the speaker pass has already covered the
        whole file; its clock is divided by that audio, never by the
        fraction transcription has reached, which would open the figure
        hours too high."""
        h = RunCardHarness(diarize=True)
        h.file_paths.append("a.wav")
        h.file_status["a.wav"] = "running"
        h._run_started_paths.add("a.wav")
        h.file_durations["a.wav"] = 846.0
        h._current_file_path = "a.wav"
        h._current_phase_code = "transcribing"
        # Speaker pass took 473 s over the whole 846 s file; transcription
        # has spent 30 s covering 60 s of audio.
        h._diarize_wall_current = 473.0
        h._transcribe_wall_current = 30.0
        h._batch_audio_done_current = 60.0
        got = h._hour_takes_all_s()
        expected = 3600.0 * (30.0 / 60.0 + 473.0 / 846.0)
        self.assertAlmostEqual(got, expected, places=1)
        # About 64 minutes — the same order as the settlement figure,
        # never hours.
        self.assertLess(got, 2 * 3600.0)

    def test_a_finished_speaker_pass_is_not_counted_again(self):
        """At the handover the phase reads "initializing" while the
        engine's estimate resets; the pass that just ran must not be
        re-counted into the whole-file figure."""
        h = RunCardHarness(diarize=True)
        h.file_paths.append("a.wav")
        h.file_status["a.wav"] = "running"
        h._run_started_paths.add("a.wav")
        h.file_durations["a.wav"] = 846.0
        h._cal_rates = {"diarize": 1.8, "transcribe": 2.8}
        h._current_file_path = "a.wav"
        h._current_phase_code = "initializing"
        h._last_file_eta_s = None
        h._diarize_wall_current = 470.0   # the pass this file just ran
        h._transcribe_wall_current = 0.0
        self.assertAlmostEqual(h._calibrated_file_remaining_s(),
                               846.0 / 2.8, places=1)

    def test_without_rates_the_first_run_keeps_the_scoped_wording(self):
        h = RunCardHarness(diarize=True)
        h._current_phase_code = "identifying_speakers"
        h._last_file_eta_s = 300.0
        self.assertEqual(h._time_left_text(),
                         "About 5 minutes left identifying speakers")

    def test_a_finished_run_settles_on_its_line_of_record(self):
        h = RunCardHarness()
        h._run_active = lambda: False
        h._batch_audio_done = 846.0
        h._last_job_wall = 660.0
        self.assertEqual(h._run_details_lines(),
                         ["14 minutes of audio transcribed in 11 minutes."])

    def test_a_run_that_cannot_measure_itself_yet_says_it_is_measuring(self):
        """The pace sentence's slot is held from the start, so the block
        does not grow a sentence mid-run when the figure lands."""
        self.assertEqual(RunCardHarness()._run_details_lines(),
                         ["Measuring this computer’s pace…"])

    def test_stored_rates_speak_instead_of_measuring(self):
        """A machine whose pace is on record does not claim to be
        measuring it: the pace sentence stands from the first second,
        and the live measurement takes over when it lands."""
        h = RunCardHarness(diarize=True)
        h._cal_rates = {"transcribe": 3.0, "diarize": 2.0}
        lines = h._run_details_lines()
        self.assertIn("With speaker identification, this computer gets "
                      "through an hour of audio in about 49 minutes "
                      "— 20 minutes without.", lines)
        self.assertNotIn("Measuring this computer’s pace…", lines)


class _DispatchHarness(RunCardHarness):
    """The card as the engine's progress event reaches it."""

    _handle_event = TranscriberApp._handle_event
    _note_phase = TranscriberApp._note_phase
    _phase_group = TranscriberApp._phase_group
    _surface_phase = TranscriberApp._surface_phase
    _ETA_WARMUP_TRANSCRIBE = TranscriberApp._ETA_WARMUP_TRANSCRIBE

    def _run_active(self):
        """A run is going, unless a test says otherwise — a progress figure
        is only acted on while there is a run for it to be about."""
        return self.run_active

    def __init__(self, diarize=False, run_active=True):
        self.run_active = run_active
        super().__init__(diarize=diarize)
        from hebrewscribe.ui.eta import EtaSmoother
        self.title_pct = []
        self.current_phase_var = _Var("")
        self.current_file_var = _Var("a.wav")
        self._current_file_idx = 1
        self._current_file_total = 2
        self._last_file_speed = None
        self._last_file_eta = None
        self._last_file_elapsed_s = 0.0
        self._eta_smoother = EtaSmoother()
        self._eta_phase_group = None

    def _update_banner(self, state, text=""):
        pass

    def set_tree_row(self, path_str, status=None):
        self.redrawn.append(path_str)

    # -- recorded seam ----------------------------------------------------
    def _apply_app_state(self, state, **kwargs):
        self.title_pct.append(kwargs.get("file_pct"))

    # -- inert collaborators ----------------------------------------------
    def _ensure_determinate_progress(self):
        pass

    def _refresh_run_details(self):
        pass

    def _report(self, phase, percent):
        self._handle_event("current_progress", {
            "path": "a.wav", "phase": phase, "percent": percent,
            "elapsed": 10.0, "speed": 1.0, "eta": 60.0})


class TestTheFilesBarIsDrawnOnce(unittest.TestCase):
    """The card is the one writer on the bar. A second writer working
    from the raw per-pass figure lands after it, and the bar swings
    between the two for the length of the pass."""

    def test_the_speaker_pass_drives_the_bar_to_the_figures_half(self):
        h = _DispatchHarness(diarize=True)
        h._report("identifying_speakers", 98.0)
        self.assertEqual(h._asked_of(h.current_progress), [49.0])
        self.assertEqual(h.current_progress["value"], 49.0)

    def test_transcription_is_asked_for_its_own_figure(self):
        h = _DispatchHarness(diarize=False)
        h._report("transcribing", 42.0)
        self.assertEqual(h._asked_of(h.current_progress), [42.0])


class TestTheTitleStatesTheWholeFile(unittest.TestCase):
    """The title and the taskbar take the same figure the card leads
    with, so neither runs backwards as one pass hands over to the next."""

    def test_the_speaker_pass_does_not_read_as_nearly_done(self):
        h = _DispatchHarness(diarize=True)
        h._report("identifying_speakers", 98.0)
        self.assertEqual(h.title_pct, [49.0])

    def test_the_title_and_the_card_agree(self):
        h = _DispatchHarness(diarize=True)
        h._report("transcribing", 20.0)
        self.assertEqual(h._run_pct_var.get(), "60%")
        self.assertEqual(h.title_pct, [60.0])

    def test_the_speed_reading_measures_the_whole_file(self):
        h = _DispatchHarness(diarize=True)
        h._report("identifying_speakers", 98.0)
        self.assertEqual(h._current_file_pct, 49.0)


if __name__ == "__main__":
    unittest.main()


class TestTheFiguresCannotStateNonsense(unittest.TestCase):
    """Three readings a run card must never show.

    Each was reachable: the queue can shrink under a run, a percentage can
    arrive as something that is not a number, and a last figure can arrive
    behind the event that ended the run.
    """

    def test_a_percentage_that_is_not_a_number_reads_as_nothing_done(self):
        """min() keeps its first argument when a NaN comparison fails, so
        the plain clamp turned "no idea" into "finished"."""
        self.assertEqual(presenter.clamp_percent(float("nan")), 0.0)
        self.assertEqual(presenter.clamp_percent("banana"), 0.0)
        self.assertEqual(presenter.clamp_percent(None), 0.0)

    def test_a_percentage_is_held_between_nothing_and_everything(self):
        self.assertEqual(presenter.clamp_percent(-40), 0.0)
        self.assertEqual(presenter.clamp_percent(140), 100.0)
        self.assertEqual(presenter.clamp_percent(42.5), 42.5)
        self.assertEqual(presenter.clamp_percent("60"), 60.0)

    def test_the_file_being_worked_on_never_outnumbers_the_queue(self):
        """Removing files mid-run leaves fewer than the run started with, so
        the index can pass the total. Read off the source rather than a
        harness: the title is composed inside _apply_app_state, which reaches
        the taskbar, the banner and the panels on its way."""
        import ast
        import inspect
        source = inspect.getsource(TranscriberApp._apply_app_state)
        tree = ast.parse(source.lstrip())
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        self.assertIn("shown_total", names,
                      "the title still counts against the raw total")

    def test_a_figure_arriving_after_the_run_is_ignored(self):
        h = _DispatchHarness(run_active=False)
        before = h.current_phase_var.get()
        h._handle_event("current_progress",
                        {"path": "a.wav", "phase": "transcribing",
                         "percent": 88.0, "elapsed": 1.0,
                         "speed": 1.0, "eta": 1.0})
        self.assertEqual(h.current_phase_var.get(), before)


class _FakeDetailsText:
    """The Details Text widget as the refresh sees it, recording every
    operation that would move pixels."""

    def __init__(self):
        self.ops = []
        self.height = 3
        self.content = ""

    def configure(self, **kwargs):
        if "height" in kwargs:
            self.height = kwargs["height"]
            self.ops.append(("height", kwargs["height"]))

    def delete(self, *_args):
        self.ops.append(("rewrite",))
        self.content = ""

    def insert(self, _index, text, *_tags):
        self.content += text

    def cget(self, _key):
        return self.height

    def winfo_width(self):
        return 354

    def winfo_ismapped(self):
        return True

    def update_idletasks(self):
        self.ops.append(("layout",))

    def count(self, *_args):
        return (4,)


class _RefreshHarness(RunCardHarness):
    _refresh_run_details = TranscriberApp._refresh_run_details

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._run_details_open = True
        self._details_rendered = None
        self._details_measured_width = None
        self._run_details_text = _FakeDetailsText()
        self._batch_wall_start = time.time() - 90.0


class TestTheDetailsRefreshHoldsStill(unittest.TestCase):
    """The panel refreshes on every engine report; only a sentence that
    actually changed may touch the widget. A rewrite-and-remeasure per
    report would resize the card and shake the whole column."""

    def test_an_unchanged_report_touches_nothing(self):
        h = _RefreshHarness()
        h._refresh_run_details()
        self.assertIn(("rewrite",), h._run_details_text.ops)
        h._run_details_text.ops.clear()
        h._refresh_run_details()
        self.assertEqual(h._run_details_text.ops, [])

    def test_a_changed_sentence_rewrites_without_resizing(self):
        h = _RefreshHarness()
        h._refresh_run_details()
        h._run_details_text.ops.clear()
        h._batch_wall_start -= 120.0  # "Running for" moves a minute
        h._refresh_run_details()
        ops = [op[0] for op in h._run_details_text.ops]
        self.assertIn("rewrite", ops)
        # The wrapped line count did not move, so the height is not set
        # -- the set itself relays everything beneath the card.
        self.assertNotIn("height", ops)


class _LivenessHarness:
    """The breathing ticker's world: a live worker, a still card."""

    _liveness_tick = TranscriberApp._liveness_tick
    _liveness_fg = TranscriberApp._liveness_fg
    _soft_fg = TranscriberApp._soft_fg
    _hex_to_rgb = staticmethod(TranscriberApp._hex_to_rgb)
    _STALL_AFTER_S = TranscriberApp._STALL_AFTER_S
    _STALL_ESCALATE_S = TranscriberApp._STALL_ESCALATE_S
    _STALL_MIX = TranscriberApp._STALL_MIX
    CLR_RUNNING_FG = "#1a3a7a"
    CLR_PAUSED_FG = "#92400e"

    class _Alive:
        def is_alive(self):
            return True

    def __init__(self, gap):
        self.worker_thread = self._Alive()
        self._run_paused = False
        self._ack_pending = None
        self._last_progress_mono = time.monotonic() - gap
        self._stall_cycles = 0
        self._stall_escalated = False
        self._liveness_soft = False
        self._liveness_id = None
        self._run_time_left_var = _Var("")
        self.colours = []
        harness = self

        class _Label:
            def configure(self, foreground=None, **_kw):
                harness.colours.append(foreground)

        self._run_pct_label = _Label()

    def after(self, _ms, _fn):
        return "id"


class TestTheBreathReachesFullDepth(unittest.TestCase):
    """The fade governs the breath's onset, not every gap: from the
    second cycle the trough holds its full depth, so the pulse stays
    visible between the reports of a slow but healthy pass."""

    def test_the_second_trough_is_the_full_mix(self):
        h = _LivenessHarness(gap=10.0)
        for _ in range(3):
            h._liveness_tick()
        full = h._soft_fg(h.CLR_RUNNING_FG, h._STALL_MIX)
        half = h._soft_fg(h.CLR_RUNNING_FG, h._STALL_MIX * 0.5)
        self.assertEqual(h.colours[0], half)   # onset, softened
        self.assertEqual(h.colours[2], full)   # second trough, full depth
        self.assertEqual(h.colours[1], h.CLR_RUNNING_FG)

    def test_a_long_stall_gets_words(self):
        h = _LivenessHarness(gap=25.0)
        h._liveness_tick()
        self.assertEqual(h._run_time_left_var.get(),
                         "Still working — a long stretch of audio…")
        # Said once; the pulse carries on without rewriting the line.
        h._run_time_left_var.set("marker")
        h._liveness_tick()
        self.assertEqual(h._run_time_left_var.get(), "marker")

    def test_a_report_resets_the_breath(self):
        h = _LivenessHarness(gap=25.0)
        h._liveness_tick()
        h._last_progress_mono = time.monotonic()
        h._liveness_tick()
        self.assertEqual(h._stall_cycles, 0)
        self.assertFalse(h._stall_escalated)
        self.assertEqual(h.colours[-1], h.CLR_RUNNING_FG)
