"""The presenter's strings, pinned exactly.

The presenter is the single source of the words the app shows. Every
expectation is written out in full so a drifted word fails loudly rather
than passing a property check.
"""

from hebrewscribe.ui import presenter


class TestPhaseLabels:
    def test_the_fixed_phases(self):
        assert presenter.phase_label("transcribing") == "Transcribing"
        assert presenter.phase_label("transcribing_complete") == \
            "Transcribing complete"
        assert presenter.phase_label("transcribing_openai") == \
            "Transcribing (openai-whisper)"
        assert presenter.phase_label("initializing") == "Getting ready…"
        assert presenter.phase_label("writing_outputs") == "Writing outputs"
        assert presenter.phase_label("identifying_speakers") == \
            "Identifying speakers…"
        assert presenter.phase_label("grouping_speakers") == \
            "Grouping speakers…"

    def test_the_counted_phases(self):
        assert presenter.phase_label("preparing", idx=3, total=7) == \
            "Preparing file 3/7"
        assert presenter.phase_label("retrying", idx=3, total=7) == \
            "Retrying 3/7"

    def test_a_counted_phase_without_its_counters_stays_readable(self):
        """The counters are optional on the event, so a post without them
        must never print the holes ("Preparing file None/None")."""
        assert presenter.phase_label("preparing") == "Preparing…"
        assert presenter.phase_label("retrying") == "Retrying…"

    def test_an_unknown_token_shows_itself(self):
        assert presenter.phase_label("someday_phase") == "someday_phase"


class TestJobStatus:
    def test_the_fixed_lines(self):
        assert presenter.job_status_line("loading_model") == "Loading model…"
        assert presenter.job_status_line("redownloading_model") == \
            "Re-downloading model (cache was corrupt)…"
        assert presenter.job_status_line("loading_speaker_model") == \
            "Loading speaker identification model…"
        assert presenter.job_status_line("model_ready") == \
            "Model loaded. Ready to transcribe."

    def test_the_file_line(self):
        assert presenter.job_status_line(
            "file", idx=2, total=5, name="talk.mp3") == "2/5: talk.mp3"

    def test_the_retry_file_line(self):
        assert presenter.job_status_line(
            "file", idx=2, total=5, name="talk.mp3", retry=True) == \
            "2/5: talk.mp3 (retry)"

    def test_an_rtl_name_gets_its_bidi_base(self):
        line = presenter.file_line(1, 1, "שיחה.mp3")
        assert line.startswith("1/1: ")
        # RLE ... PDF + trailing LRM, exactly as bidi_name wraps names.
        assert "‫" in line and "‬" in line

    def test_a_file_status_without_its_details_degrades_to_the_code(self):
        """The registry marks the file details optional, so a post without
        them must render something visible rather than raise."""
        assert presenter.job_status_line("file") == "file"


class TestTheStateBanner:
    """The strip across the top says which state the run is in, and nothing
    else — no file, no percentage, no counts."""

    def test_each_state_is_one_word(self):
        assert presenter.banner_word("running") == "Transcribing"
        assert presenter.banner_word("paused") == "Paused"
        assert presenter.banner_word("stopped") == "Stopped"
        assert presenter.banner_word("cancelled") == "Cancelled"
        assert presenter.banner_word("cancelling") == "Cancelling…"
        assert presenter.banner_word("complete") == "Done"

    def test_a_run_that_died_says_so(self):
        assert presenter.banner_word("failed") == "Run failed"

    def test_a_queue_merely_waiting_carries_no_banner(self):
        assert presenter.banner_word("idle") == ""
        assert presenter.banner_word("ready") == ""

    def test_no_word_names_a_file_or_a_figure(self):
        for word in ("running", "paused", "stopped", "cancelled",
                     "complete", "failed"):
            rendered = presenter.banner_word(word)
            assert "%" not in rendered and "/" not in rendered
            assert not any(ch.isdigit() for ch in rendered)


class TestTheRunningBannerFollowsThePhase:
    """One vocabulary for one run: the banner names what the run is doing
    now, not the stage it will reach later."""

    def test_before_the_first_file_there_is_only_the_model(self):
        assert presenter.running_banner_word("") == "Loading model"

    def test_the_speaker_pass_is_named(self):
        assert presenter.running_banner_word("identifying_speakers") == \
            "Identifying speakers"
        assert presenter.running_banner_word("grouping_speakers") == \
            "Identifying speakers"

    def test_everything_else_is_transcription(self):
        for phase in ("preparing", "initializing", "transcribing",
                      "writing_outputs"):
            assert presenter.running_banner_word(phase) == "Transcribing"


class TestTheDownloadBanner:
    """The one banner that carries a figure: nothing else on screen reports
    a first-use model download, which runs to gigabytes."""

    def test_it_states_how_far_it_has_got(self):
        assert presenter.download_banner(43.0, 712.0, 1650.0) == (
            "Downloading the language model — 43% (712 of 1650 MB)")

    def test_before_the_first_figure_arrives(self):
        assert presenter.download_banner(None, None, None) == (
            "Downloading the language model…")

    def test_a_percentage_with_no_sizes_still_reads(self):
        assert presenter.download_banner(7.0, None, None) == (
            "Downloading the language model — 7%")


class TestQueueStatus:
    """The words a queue row shows, one per engine status code."""

    def test_each_code(self):
        assert presenter.status_text("queued") == "Waiting"
        assert presenter.status_text("running") == "Transcribing"
        assert presenter.status_text("done") == "Done"
        assert presenter.status_text("cancelling") == "Cancelling…"
        assert presenter.status_text("failed") == "Didn’t work"
        assert presenter.status_text("cancelled") == "Cancelled"

    def test_every_code_the_engine_uses_has_a_word(self):
        from hebrewscribe.core.session import STATUS_CODES
        for code in STATUS_CODES:
            assert presenter.status_text(code) != code, \
                f"{code!r} has no word in the presenter"

    def test_the_running_row_follows_the_phase(self):
        """The running file spends whole minutes in the speaker pass, and
        its row says so rather than promising transcription."""
        assert presenter.status_text(
            "running", phase="identifying_speakers") == "Identifying speakers"
        assert presenter.status_text(
            "running", phase="grouping_speakers") == "Identifying speakers"
        assert presenter.status_text("running", phase="transcribing") == \
            "Transcribing"

    def test_an_unknown_code_shows_itself(self):
        assert presenter.status_text("someday_status") == "someday_status"


class TestTranscriptAction:
    """What a row's Transcript column offers."""

    def test_a_finished_file_offers_the_way_to_the_folder(self):
        """Not "Show": clicking the rest of the row shows the transcript in
        the pane, so one row would offer the same word for two things."""
        assert presenter.transcript_action("done", has_outputs=True) == \
            "Show in folder"

    def test_a_finished_file_with_nothing_written_offers_nothing(self):
        assert presenter.transcript_action("done", has_outputs=False) == ""

    def test_a_failed_file_offers_the_reason(self):
        assert presenter.transcript_action("failed") == "See why"

    def test_the_rest_offer_nothing(self):
        for code in ("queued", "running", "cancelled"):
            assert presenter.transcript_action(code, has_outputs=True) == "", \
                f"{code!r} offered something"


class TestDurationsInWords:
    """The run card states lengths of time the way a reader says them."""

    def test_minutes(self):
        assert presenter.duration_words(60) == "1 minute"
        assert presenter.duration_words(3240) == "54 minutes"
        assert presenter.duration_words(1800) == "30 minutes"

    def test_hours(self):
        assert presenter.duration_words(9480) == "2 hours 38 minutes"
        assert presenter.duration_words(7260) == "2 hours 1 minute"
        assert presenter.duration_words(3600) == "1 hour"
        assert presenter.duration_words(7200) == "2 hours"

    def test_anything_under_a_minute(self):
        assert presenter.duration_words(0) == "less than a minute"
        assert presenter.duration_words(59) == "less than a minute"

    def test_nothing_to_say(self):
        assert presenter.duration_words(None) is None
        assert presenter.duration_words(-1) is None


class TestTheRunCardsProgress:
    """The passes weigh evenly into the one figure until a measured
    share says otherwise, so a finished speaker pass reads 50%."""

    def test_with_speakers_off_it_is_the_transcription(self):
        assert presenter.file_percent("transcribing", 42.0, False) == 42.0

    def test_the_speaker_pass_is_the_figures_first_half(self):
        assert presenter.file_percent(
            "identifying_speakers", 60.0, True) == 30.0

    def test_grouping_speakers_is_still_the_speaker_pass(self):
        assert presenter.file_percent(
            "grouping_speakers", 95.0, True) == 47.5

    def test_a_finished_speaker_pass_reads_half(self):
        assert presenter.file_percent("transcribing", 0.0, True) == 50.0

    def test_transcription_carries_on_from_half(self):
        assert presenter.file_percent("transcribing", 42.0, True) == 71.0

    def test_a_measured_share_weights_the_halves(self):
        """With the passes' costs on record the figure states the work,
        not the pass count: a finished speaker pass that took 61% of the
        wall time reads 61%."""
        assert presenter.file_percent(
            "identifying_speakers", 100.0, True, speaker_share=0.61) == 61.0
        assert presenter.file_percent(
            "transcribing", 0.0, True, speaker_share=0.61) == 61.0
        # Without a share the halves stay even.
        assert presenter.file_percent(
            "transcribing", 0.0, True, speaker_share=None) == 50.0

    def test_the_cancelled_receipt_is_one_figure(self):
        assert ["".join(t for t, _f in line)
                for line in presenter.run_cancelled_parts("4 minutes")] == [
            "Ran for 4 minutes."]

    def test_a_percentage_outside_the_bar_is_clamped(self):
        assert presenter.file_percent("transcribing", 140.0, False) == 100.0
        assert presenter.file_percent("transcribing", -5.0, False) == 0.0


class TestTheRunCardsDetails:
    def test_all_three_sentences(self):
        assert presenter.run_details("54 minutes", "2 hours 38 minutes",
                                     "50 minutes", "27 minutes",
                                     "30 minutes") == [
            "This run: 54 minutes of 2 hours 38 minutes of audio "
            "transcribed, about "
            "50 minutes to go.",
            "Running for 27 minutes.",
            "This computer transcribes an hour of audio in about "
            "30 minutes.",
        ]

    def test_a_figure_it_cannot_state_yet_drops_its_sentence(self):
        assert presenter.run_details("54 minutes", "2 hours 38 minutes",
                                     None, "27 minutes", None) == [
            "This run: 54 minutes of 2 hours 38 minutes of audio "
            "transcribed.",
            "Running for 27 minutes.",
        ]

    def test_the_last_minute_is_not_hedged_twice(self):
        """"about less than a minute" hedges a hedge; the floor reading
        stands on its own."""
        assert presenter.run_details("13 minutes", "14 minutes",
                                     "less than a minute", None, None) == [
            "This run: 13 of 14 minutes of audio transcribed, "
            "less than a minute to go.",
        ]

    def test_nothing_known_says_nothing(self):
        assert presenter.run_details(None, None, None, None, None) == []

    def test_a_speaker_run_states_the_whole_pipeline_beside_the_pace(self):
        """One verb, two figures: an hour of audio with speaker
        identification on costs about twice the transcription alone, and
        the sentence says both so they cannot read as one promise."""
        assert presenter.run_details(None, None, None, None, "22 minutes",
                                     "45 minutes") == [
            "With speaker identification, this computer gets through an "
            "hour of audio in about 45 minutes — 22 minutes without.",
        ]

    def test_the_speaker_pass_states_what_it_knows(self):
        """Before anything is transcribed the pass has no percentages to
        state, but the file's length and which pass this is are known."""
        assert ["".join(t for t, _f in line)
                for line in presenter.speaker_pass_parts("14 minutes")] == [
            "This file: 14 minutes of audio. "
            "Identifying the speakers — the first of two passes.",
        ]
        assert ["".join(t for t, _f in line)
                for line in presenter.speaker_pass_parts(None)] == [
            "Identifying the speakers — the first of two passes.",
        ]

    def test_the_settlement_line_once_the_run_is_over(self):
        assert ["".join(t for t, _f in line) for line in
                presenter.run_settled_parts("14 minutes", "11 minutes")] == [
            "14 minutes of audio transcribed in 11 minutes.",
        ]


class TestTheDetailsSentencesCarryTheirFigures:
    """Each sentence comes apart so the numbers can be weighted, and joins
    back into exactly the sentence the plain form gives."""

    ARGS = ("54 minutes", "2 hours 38 minutes", "50 minutes",
            "27 minutes", "30 minutes")

    def test_the_figures_are_marked_and_the_words_are_not(self):
        first = presenter.run_details_parts(*self.ARGS)[0]
        # Only the numerals carry weight; their units read in the
        # sentence's own voice.
        assert [text for text, figure in first if figure] == [
            "54", "2", "38", "50"]
        assert "".join(t for t, _f in first) == (
            "This run: 54 minutes of 2 hours 38 minutes of audio "
            "transcribed, about 50 minutes to go.")

    def test_the_two_forms_never_drift(self):
        assert ["".join(t for t, _f in line)
                for line in presenter.run_details_parts(*self.ARGS)] ==             presenter.run_details(*self.ARGS)

    def test_a_sentence_the_run_cannot_state_is_dropped_from_both(self):
        assert presenter.run_details_parts(None, None, None, None, None) == []
        assert presenter.run_details(None, None, None, None, None) == []


class TestTheTimeLeftLine:
    def test_running(self):
        assert presenter.time_left_line("8 minutes") == \
            "About 8 minutes left on this file"

    def test_running_before_it_can_tell(self):
        """Never a promise it cannot keep: the line says what the app is
        doing — sampling the pace — not that an answer is due."""
        assert presenter.time_left_line(None, phase="transcribing") == \
            "Measuring how long this will take…"
        assert presenter.time_left_line(
            None, phase="identifying_speakers") == \
            "Measuring how long this will take…"

    def test_before_the_first_file_it_says_nothing(self):
        """No phase means no file: the model is loading, and nothing is
        being measured that the line could honestly describe."""
        assert presenter.time_left_line(None) == ""

    def test_an_estimate_made_during_the_speaker_pass_names_the_pass(self):
        """The hook's estimate covers the speaker pass alone, so claiming
        the whole file would understate every time."""
        assert presenter.time_left_line(
            "5 minutes", phase="identifying_speakers") == \
            "About 5 minutes left identifying speakers"
        assert presenter.time_left_line(
            "5 minutes", phase="grouping_speakers") == \
            "About 5 minutes left identifying speakers"

    def test_the_last_minute_is_not_hedged_twice(self):
        assert presenter.time_left_line("less than a minute") == \
            "Less than a minute left on this file"
        assert presenter.time_left_line(
            "less than a minute", paused=True) == \
            "Paused — less than a minute left when you resume"

    def test_paused(self):
        assert presenter.time_left_line("8 minutes", paused=True) == \
            "Paused — about 8 minutes left when you resume"

    def test_paused_before_it_can_tell(self):
        assert presenter.time_left_line(None, paused=True) == "Paused"

    def test_paused_during_the_speaker_pass_still_names_the_pass(self):
        assert presenter.time_left_line(
            "5 minutes", paused=True, phase="identifying_speakers") == (
            "Paused — about 5 minutes left identifying speakers")


class TestPlanCard:
    """The plan card states what a Start would do, in the words the design
    settled on."""

    def test_the_language_row(self):
        assert presenter.language_row("Hebrew") == "Hebrew"
        assert presenter.language_row("Hebrew", False) == "Hebrew"

    def test_the_language_row_names_a_translated_transcript(self):
        assert presenter.language_row("Hebrew", True) == \
            "Hebrew, translated to English"

    def test_the_accuracy_row(self):
        assert presenter.accuracy_row("fast") == "As fast as possible"
        assert presenter.accuracy_row("balanced") == \
            "Balanced speed and accuracy"
        assert presenter.accuracy_row("quality") == "Most accurate"
        assert presenter.accuracy_row("custom") == "Custom settings"

    def test_the_speakers_row(self):
        assert presenter.speakers_row(False) == "No speaker labels"
        assert presenter.speakers_row(True) == "Automatic speaker labels"
        assert presenter.speakers_row(True, 1) == "1 speaker"
        assert presenter.speakers_row(True, 4) == "4 speakers"

    def test_a_count_is_only_read_where_labelling_is_on(self):
        assert presenter.speakers_row(False, 4) == "No speaker labels"

    def test_the_formats_row(self):
        assert presenter.formats_row(["txt"]) == "Text"
        assert presenter.formats_row(["txt", "srt"]) == "Text and Subtitles"
        assert presenter.formats_row(["txt", "srt", "json"]) == \
            "Text, Subtitles and Data"
        assert presenter.formats_row([]) == "Nothing — choose a format"

    def test_the_formats_row_keeps_one_order(self):
        # Whatever order they were ticked in, the row reads the same.
        assert presenter.formats_row(["json", "txt"]) == "Text and Data"

    def test_the_save_to_row(self):
        assert presenter.save_to_row("Transcripts", True) == \
            "Next to the audio"
        assert presenter.save_to_row("Transcripts", False) == "Transcripts"
        assert presenter.save_to_row("", False) == "Choose a folder"

    def test_the_readiness_line(self):
        assert presenter.readiness_line("Hebrew", True) == \
            "The Hebrew model is ready on this computer."
        assert presenter.readiness_line("Hebrew", False, "1.6 GB") == \
            "The Hebrew model downloads 1.6 GB on first use."
        assert presenter.readiness_line("English", False) == \
            "The English model downloads on first use."

    def test_the_subtitle(self):
        assert presenter.plan_subtitle(0) == \
            "What will happen when you press Start transcription"
        assert presenter.plan_subtitle(1) == "1 file"
        assert presenter.plan_subtitle(5, "2:37:42") == \
            "5 files · 2:37:42 of audio"


class TestWhatEachPaneCallsItself:
    """Both headings say what the pane below is showing, and change with it."""

    def test_the_run_pane_names_the_file_under_way(self):
        assert presenter.run_subtitle(2, 5, "interview.m4a") == (
            "File 2 of 5 · interview.m4a")

    def test_an_rtl_name_keeps_its_direction(self):
        line = presenter.run_subtitle(1, 2, "ישיבה.mp3")
        assert line.startswith("File 1 of 2 · ")
        assert "ישיבה" in line

    def test_the_run_pane_states_the_outcome_once_it_is_over(self):
        assert presenter.outcome_subtitle(4, 5) == "4 of 5 files transcribed"
        assert presenter.outcome_subtitle(1, 5) == "1 of 5 files transcribed"
        assert presenter.outcome_subtitle(0, 3) == "0 of 3 files transcribed"
        # A single-file run speaks of the file, not of "0 of 1".
        assert presenter.outcome_subtitle(0, 1) == (
            "The file wasn’t transcribed")
        assert presenter.outcome_subtitle(1, 1) == "The file was transcribed"

    def test_the_plan_counts_only_what_a_press_would_run(self):
        assert presenter.plan_subtitle(2, "1:10:52", waiting=True) == (
            "2 files waiting · 1:10:52 of audio")

    def test_a_fresh_queue_does_not_call_its_files_waiting(self):
        assert presenter.plan_subtitle(5, "2:37:42") == (
            "5 files · 2:37:42 of audio")

    def test_the_queue_teaches_the_row_click_once_there_is_one(self):
        assert presenter.queue_subtitle() == "Add files or folders to transcribe"
        assert presenter.queue_subtitle(has_transcripts=True) == (
            "Click a finished file to read its transcript")

    def test_an_addition_to_a_finished_session_says_what_to_do_next(self):
        assert presenter.queue_subtitle(has_transcripts=True, added=2) == (
            "2 files added — press Start to transcribe them")
        assert presenter.queue_subtitle(has_transcripts=True, added=1) == (
            "One file added — press Start to transcribe them")

    def test_filling_an_empty_queue_is_not_worth_announcing(self):
        """Every row is new, so naming them adds nothing."""
        assert presenter.queue_subtitle(added=5) == (
            "Add files or folders to transcribe")


class TestTheTranscriptPanelsHeader:
    """What the panel says about the file it is holding, beside its name."""

    def test_the_length_alone_when_nobody_was_labelled(self):
        assert presenter.transcript_meta("42:15") == "42:15"

    def test_the_speakers_the_run_actually_found(self):
        assert presenter.transcript_meta("42:15", 2) == "42:15 · 2 speakers"
        assert presenter.transcript_meta("42:15", 1) == "42:15 · 1 speaker"

    def test_a_file_whose_length_is_unknown_still_counts_them(self):
        assert presenter.transcript_meta("", 3) == "3 speakers"

    def test_nothing_to_say_says_nothing(self):
        assert presenter.transcript_meta("", 0) == ""


class TestTheResultCard:
    """What the pane says once the run is over."""

    def test_a_finished_run_counts_its_transcripts(self):
        assert presenter.result_headline(4, False) == "4 transcripts ready"
        assert presenter.result_headline(1, False) == "1 transcript ready"

    def test_a_run_that_ended_early_names_its_ending(self):
        """Cancelled for the abandon action, Stopped for stop-after-file —
        the same pair the banner uses, never traded for each other."""
        assert presenter.result_headline(1, True) == \
            "Stopped — 1 transcript ready"
        assert presenter.result_headline(1, True, cancelled=True) == \
            "Cancelled — 1 transcript ready"

    def test_the_detail_line_carries_the_receipt(self):
        """The run's closing figures land where the outcome is read: a
        cancelled run says how long it ran, a finished one what it did
        in how long."""
        assert presenter.result_detail(
            "out13", "Text", 0, False, 0, ran_for="1 minute") == (
            "Nothing was written to “out13”. Ran for 1 minute.")
        assert presenter.result_detail(
            "out12", "Text and Subtitles", 0, False, 1,
            ran_for="11 minutes", audio_done="14 minutes") == (
            "Saved to “out12” as Text and Subtitles. "
            "14 minutes of audio in 11 minutes.")

    def test_a_run_that_produced_nothing(self):
        assert presenter.result_headline(0, False) == "No transcripts"
        # The ending's word alone: the detail line beneath carries the
        # absence with the folder's name, and saying it twice stacked
        # two negations.
        assert presenter.result_headline(0, True) == "Stopped"
        assert presenter.result_headline(0, True, cancelled=True) == \
            "Cancelled"

    def test_the_detail_says_where_they_went(self):
        assert presenter.result_detail("Next to the audio",
                                       "Text and Subtitles", 0, True,
                                       done=2) == \
            "Saved next to the audio as Text and Subtitles."

    def test_a_chosen_folder_is_quoted_by_the_name_it_was_given(self):
        assert presenter.result_detail("HebrewScribe Output",
                                       "Text and Subtitles", 0, False,
                                       done=2) == \
            "Saved to “HebrewScribe Output” as Text and Subtitles."

    def test_a_run_that_wrote_nothing_claims_no_save(self):
        """The sentence is composed from outcomes, never from the plan: a
        cancelled run that produced nothing must not state a save — and it
        names the place it wrote nothing to, rather than restating the
        headline's negative."""
        assert presenter.result_detail("out2", "Text and Subtitles", 0,
                                       False, done=0) == \
            "Nothing was written to “out2”."
        assert presenter.result_detail("x", "Text", 0, True, done=0) == \
            "Nothing was written next to the audio."

    def test_the_detail_says_what_is_left(self):
        assert presenter.result_detail("Next to the audio", "Text", 3,
                                       True, done=0) == \
            "3 files were not started. Start again to carry on with them."
        assert presenter.result_detail("Next to the audio", "Text", 1,
                                       True, done=0) == \
            "1 file was not started. Start again to carry on with it."

    def test_a_partial_run_states_both(self):
        assert presenter.result_detail("out", "Text", 3, False, done=2) == (
            "Saved to “out” as Text. "
            "3 files were not started. Start again to carry on with them.")

    def test_the_button_names_the_action_without_a_pronoun(self):
        assert presenter.result_show_button(1) == "Show in folder"
        assert presenter.result_show_button(4) == "Show in folder"

    def test_one_failure_is_named(self):
        assert presenter.failure_strip(["voice_memo.wav"]) == \
            "voice_memo.wav could not be transcribed."

    def test_several_failures_are_counted(self):
        assert presenter.failure_strip(["a.wav", "b.wav"]) == \
            "2 files could not be transcribed."

    def test_a_hebrew_name_gets_its_bidi_base(self):
        strip = presenter.failure_strip(["שיחה.mp3"])
        assert "‫" in strip and "‬" in strip

    def test_nothing_failed_says_nothing(self):
        assert presenter.failure_strip([]) == ""


class TestTheRunErrorStrip:
    """A run that stops before it reaches a file names no file, so the
    reason is stated on its own."""

    def test_the_reason_is_quoted(self):
        assert presenter.run_error_strip("CUDA out of memory") == \
            "The run stopped: CUDA out of memory"

    def test_the_traceback_under_it_is_left_to_the_log(self):
        message = ("Connection timed out\n\n"
                   "Traceback (most recent call last):\n  File ...")
        assert presenter.run_error_strip(message) == \
            "The run stopped: Connection timed out"

    def test_a_message_that_says_nothing_still_says_the_run_stopped(self):
        assert presenter.run_error_strip("  \n  ") == \
            "The run stopped. No reason was reported."


class TestRunSummary:
    def test_finished(self):
        assert presenter.run_summary(3, 1) == \
            "Finished. Completed: 3. Failed: 1."

    def test_cancelled(self):
        assert presenter.run_summary(2, 0, cancelled=True) == \
            "Cancelled. Completed: 2. Failed: 0."

    def test_stopped(self):
        assert presenter.run_summary(1, 0, stopped=True) == \
            "Stopped after current file. Completed: 1. Failed: 0."


class TestSelfTestLines:
    def test_each_status(self):
        assert presenter.selftest_check_line("ok", "ffmpeg is available") == \
            "[OK] ffmpeg is available"
        assert presenter.selftest_check_line(
            "warn", "ffmpeg not found (pre-conversion disabled)") == \
            "[WARN] ffmpeg not found (pre-conversion disabled)"
        assert presenter.selftest_check_line(
            "fail", "Test audio clip not found") == \
            "[FAIL] Test audio clip not found"
        assert presenter.selftest_check_line(
            "skip", "Cancelled by user") == "[--] Cancelled by user"

    def test_the_step_lines(self):
        assert presenter.selftest_step("loading_model") == \
            "Loading test model…"
        assert presenter.selftest_step("transcribing") == \
            "Transcribing test clip…"
        assert presenter.selftest_step("writing_outputs") == \
            "Testing output writing…"
        assert presenter.selftest_step("loading_speaker_model") == \
            "Loading speaker model…"

    def test_each_check_is_worded_from_its_code(self):
        t = presenter.selftest_check_text
        assert t("audio_found", {"name": "clip.wav"}) == \
            "Test audio clip found (clip.wav)"
        assert t("backend_ok", {"backend": "faster-whisper"}) == \
            "faster-whisper is installed"
        assert t("backend_missing", {"backend": "openai-whisper"}) == \
            "openai-whisper is not installed"
        assert t("model_loaded", {"device": "cpu"}) == "Model loaded on cpu"
        assert t("transcribed", {"count": 2}) == \
            "Transcription produced 2 segments"
        assert t("transcribed", {"count": 1}) == \
            "Transcription produced 1 segment"
        assert t("output_folder_unwritable",
                 {"folder": "D:/out", "error": "Access is denied"}) == \
            "Cannot write to the output folder: D:/out (Access is denied)"
        assert t("outputs_written", {"count": 3}) == \
            "Output files written (3 files)"
        assert t("outputs_incomplete", {"expected": 3, "count": 1}) == \
            "Expected 3 output files, got 1"
        assert t("speakers_broken", {"error": "boom"}) == \
            "Speaker identification broken: boom"
        assert t("error", {"error": "boom"}) == "boom"

    def test_the_report(self):
        class C:
            def __init__(self, status, code, params=None):
                self.status, self.code = status, code
                self.params = params or {}
        checks = [C("ok", "ffmpeg_ok"), C("warn", "ffmpeg_missing")]
        assert presenter.selftest_report(checks, True, 9.42) == \
            "[OK] ffmpeg is available\n" \
            "[WARN] ffmpeg not found (pre-conversion disabled)\n" \
            "\nAll checks passed in 9.4s"
        assert presenter.selftest_report(checks, False, 9.42) == \
            "[OK] ffmpeg is available\n" \
            "[WARN] ffmpeg not found (pre-conversion disabled)"

    def test_a_crashed_worker_has_one_sentence(self):
        assert presenter.fatal_error_text("worker_crashed") == \
            "Unexpected internal error. The details are in the log file."

    def test_recorder_errors_are_worded_from_their_codes(self):
        assert presenter.rec_error_text("mic_stalled") == (
            "The microphone has stopped sending audio. Check "
            "that it is still connected, then speak again.")
        assert presenter.rec_error_text("model_load_failed", "no disk") == \
            "Model loading failed: no disk"
        assert presenter.rec_error_text("vad_error", "boom") == \
            "VAD error: boom"
        assert presenter.rec_error_text("transcribe_error", "boom") == \
            "Transcription error: boom"
        assert presenter.rec_error_text("thread_error", "boom") == \
            "Transcription thread error: boom"
        assert presenter.rec_error_text("setup_failed", "no mic") == "no mic"
        assert presenter.rec_error_text("") == "Unknown error"


class TestRecorderStatus:
    def test_the_fixed_lines(self):
        assert presenter.rec_status_line("vad_loading") == "Loading VAD model…"
        assert presenter.rec_status_line("mic_starting") == \
            "Starting microphone…"
        assert presenter.rec_status_line("speak_now") == \
            "Recording — speak now"
        assert presenter.rec_status_line("model_preparing") == \
            "Preparing model — audio is being captured…"
        assert presenter.rec_status_line("model_loading") == \
            "Loading transcription model…"
        assert presenter.rec_status_line("transcribing") == "Transcribing…"
        assert presenter.rec_status_line("stopped") == "Recording stopped"
        assert presenter.rec_status_line("finishing_sentence") == \
            "Still finishing the last sentence — it will appear here shortly."

    def test_the_download_lines(self):
        assert presenter.rec_status_line(
            "downloading", spec="org/model") == "Downloading model: org/model…"
        assert presenter.rec_status_line(
            "downloading", percent=42.0) == "Downloading model: 42%…"
