"""Display text for the engine's structured events.

Pure functions and tables: an event carries data, and everything a user
reads is composed here, in the ui layer. The tests beside this module pin
the exact strings, so a wording change is a deliberate edit here and
nowhere else.

An unknown code renders as itself rather than raising: a new engine event
must degrade to something visible, never to a dead run.
"""

import re
from typing import Optional

from hebrewscribe.core.utils import plural
from hebrewscribe.ui.format import bidi_name

# -- phases ----------------------------------------------------------------

_PHASE_LABELS = {
    "transcribing": "Transcribing",
    "transcribing_complete": "Transcribing complete",
    "transcribing_openai": "Transcribing (openai-whisper)",
    "initializing": "Getting ready…",
    "writing_outputs": "Writing outputs",
    "identifying_speakers": "Identifying speakers…",
    "grouping_speakers": "Grouping speakers…",
}


def phase_label(phase: str, idx: Optional[int] = None,
                total: Optional[int] = None) -> str:
    # The counters are optional on the event, so a post without them still
    # reads as a phase rather than printing the holes ("file None/None").
    if phase == "preparing":
        if idx and total:
            return f"Preparing file {idx}/{total}"
        return "Preparing…"
    if phase == "retrying":
        if idx and total:
            return f"Retrying {idx}/{total}"
        return "Retrying…"
    return _PHASE_LABELS.get(phase, phase)


# -- durations a reader says out loud --------------------------------------

def duration_words(seconds: Optional[float]) -> Optional[str]:
    """A length of time as a person says it: "8 minutes", "2 hours 38".

    For the sentences the run card states, where a clock reading would ask
    the reader to do the arithmetic. ``None`` for a duration there is no
    sentence to write about.
    """
    if seconds is None or seconds < 0:
        return None
    total_minutes = int(seconds // 60)
    if total_minutes < 1:
        return "less than a minute"
    hours, minutes = divmod(total_minutes, 60)
    if not hours:
        return f"{total_minutes} minute" if total_minutes == 1 \
            else f"{total_minutes} minutes"
    head = "1 hour" if hours == 1 else f"{hours} hours"
    if not minutes:
        return head
    tail = "1 minute" if minutes == 1 else f"{minutes} minutes"
    return f"{head} {tail}"


# -- the run card's progress -----------------------------------------------

# The phases of the speaker pass. Everything else the engine reports for a
# file is transcription.
SPEAKER_PHASES = frozenset({"identifying_speakers", "grouping_speakers"})


def file_percent(phase: str, percent: float, speakers: bool,
                 speaker_share: Optional[float] = None) -> float:
    """The one figure the run card leads with, over the whole file.

    *speaker_share* is the speaker pass's measured share of the file's wall
    time, so the figure states how much of the work is behind the run
    rather than letting the card refute its own clock. Without a measured
    share the passes split evenly, so a finished speaker pass reads 50%.
    """
    percent = clamp_percent(percent)
    if not speakers:
        return percent
    share = (speaker_share
             if speaker_share is not None and 0.0 < speaker_share < 1.0
             else 0.5)
    if phase in SPEAKER_PHASES:
        return share * percent
    return share * 100.0 + (1.0 - share) * percent


_FLOOR = "less than a minute"

_NUMERAL = re.compile(r"\d+")
_PLAIN_MINUTES = re.compile(r"\d+ minutes?")


def _figure(text: str) -> "list[tuple[str, bool]]":
    """One figure's parts, with only its numerals carrying weight.

    A duration bolded whole turns Details into islands of bold; the
    numeral is what the eye hunts, so it alone takes the weight and its
    unit reads on in the sentence's own voice.
    """
    parts = []
    last = 0
    for match in _NUMERAL.finditer(text):
        if match.start() > last:
            parts.append((text[last:match.start()], False))
        parts.append((match.group(), True))
        last = match.end()
    if last < len(text):
        parts.append((text[last:], False))
    return parts


def run_details_parts(audio_done: Optional[str], audio_total: Optional[str],
                      remaining: Optional[str], working_for: Optional[str],
                      hour_takes: Optional[str],
                      hour_takes_with_speakers: Optional[str] = None,
                      measuring: bool = False,
                      ) -> "list[list[tuple]]":
    """The run's own totals behind Details, as sentences in parts.

    Each sentence is a list of ``(text, is_figure)`` pairs, so whoever draws
    them can weight the numbers without picking them back out of a finished
    string. A figure the run cannot state yet drops its sentence rather
    than printing a placeholder — except the pace sentence, whose slot
    *measuring* holds open so the block does not grow mid-run.
    """
    lines = []
    if audio_done and audio_total:
        line = [("This run: ", False)]
        if (_PLAIN_MINUTES.fullmatch(audio_done)
                and _PLAIN_MINUTES.fullmatch(audio_total)):
            # "9 of 14 minutes", not "9 minutes of 14 minutes": one unit
            # where both figures share it.
            line += (_figure(audio_done.split()[0]) + [(" of ", False)]
                     + _figure(audio_total))
        else:
            line += (_figure(audio_done) + [(" of ", False)]
                     + _figure(audio_total))
        line.append((" of audio transcribed", False))
        # The whole figure-and-tail is one unbreakable token: a wrap
        # inside it orphans "go." or severs the numeral from its unit.
        if remaining == _FLOOR:
            line += ([(", ", False)]
                     + _figure(remaining.replace(" ", " "))
                     + [(" to go.", False)])
        elif remaining:
            line += ([(", about ", False)]
                     + _figure(remaining.replace(" ", " "))
                     + [(" to go.", False)])
        else:
            line.append((".", False))
        lines.append(line)
    if working_for:
        lines.append([("Running for ", False)] + _figure(working_for)
                     + [(".", False)])
    if hour_takes and hour_takes_with_speakers:
        # The figure that applies to this run leads the sentence; the
        # transcription-only pace is the aside.
        lines.append(
            [("With speaker identification, this computer gets through "
              "an hour of audio in about ", False)]
            + _figure(hour_takes_with_speakers)
            + [(" — ", False)] + _figure(hour_takes)
            + [(" without.", False)])
    elif hour_takes:
        lines.append(
            [("This computer transcribes an hour of audio in "
              "about ", False)]
            + _figure(hour_takes) + [(".", False)])
    elif measuring:
        # The pace sentence's slot, held open so the block keeps its
        # shape when the figure lands.
        lines.append([("Measuring this computer’s pace…", False)])
    return lines


def speaker_pass_parts(file_audio: Optional[str]) -> "list[list[tuple]]":
    """The Details sentence for the speaker pass, before anything is
    transcribed: what is known — the file's length and which pass this is —
    rather than figures the pass cannot state."""
    line = []
    if file_audio:
        line += ([("This file: ", False)] + _figure(file_audio)
                 + [(" of audio. ", False)])
    line.append(("Identifying the speakers — the first of two passes.", False))
    return [line]


def run_settled_parts(audio: str, wall: str) -> "list[list[tuple]]":
    """The Details settlement line once the run is over: what it did, in
    how long."""
    return [_figure(audio) + [(" of audio transcribed in ", False)]
            + _figure(wall) + [(".", False)]]


def run_cancelled_parts(wall: str) -> "list[list[tuple]]":
    """The Details receipt for a run ended before it transcribed anything:
    how long it ran is the one figure there is."""
    return [[("Ran for ", False)] + _figure(wall) + [(".", False)]]


def run_details(audio_done: Optional[str], audio_total: Optional[str],
                remaining: Optional[str], working_for: Optional[str],
                hour_takes: Optional[str],
                hour_takes_with_speakers: Optional[str] = None,
                measuring: bool = False) -> "list[str]":
    """The same sentences as plain text, for anything that cannot weight."""
    return ["".join(text for text, _weight in line)
            for line in run_details_parts(audio_done, audio_total, remaining,
                                          working_for, hour_takes,
                                          hour_takes_with_speakers,
                                          measuring)]


def time_left_line(remaining: Optional[str], paused: bool = False,
                   phase: str = "") -> str:
    """The small line under the run card's percentage.

    An estimate made during the speaker pass covers that pass alone, so the
    line names the pass rather than promising the whole file. The floor
    reading drops its "about" — "about less than a minute" hedges a hedge.
    """
    about = "" if remaining == _FLOOR else "about "
    if paused:
        if remaining and phase in SPEAKER_PHASES:
            return f"Paused — {about}{remaining} left identifying speakers"
        return (f"Paused — {about}{remaining} left when you resume"
                if remaining else "Paused")
    if remaining:
        head = (remaining[0].upper() + remaining[1:] if remaining == _FLOOR
                else f"About {remaining}")
        tail = ("identifying speakers" if phase in SPEAKER_PHASES
                else "on this file")
        return f"{head} left {tail}"
    # No phase means no file yet — the model is loading, and nothing is
    # being measured that the line could honestly describe.
    return "Measuring how long this will take…" if phase else ""


# -- the state banner ------------------------------------------------------

# The strip across the top of the window says which state the run is in, and
# nothing else: the run card states the file's progress, the result card the
# outcome, and the queue its own counts. A state with no word here shows no
# banner at all — a queue merely sitting there is not a state worth naming.
_BANNER_WORDS = {
    "running": "Transcribing",
    "paused": "Paused",
    "complete": "Done",
    # Two endings, two words: Cancelled is the abandon action, Stopped the
    # graceful stop-after-file. The window uses each word for its own
    # ending and never trades one for the other.
    "stopped": "Stopped",
    "cancelled": "Cancelled",
    # The moment between the click and the engine's answer: every surface
    # states the request, so none goes on claiming normal work.
    "cancelling": "Cancelling…",
    "failed": "Run failed",
}


def banner_word(state: str) -> str:
    """The one word the banner carries for *state*, or "" for no banner."""
    return _BANNER_WORDS.get(state, "")


def running_banner_word(phase: str = "") -> str:
    """The banner's word while the run is going, following the phase.

    A six-minute speaker pass under a banner that says "Transcribing" is a
    window disagreeing with itself; the banner names what the run is doing
    now. Before the first file there is only the model to speak of.
    """
    if phase in SPEAKER_PHASES:
        return "Identifying speakers"
    if not phase:
        return "Loading model"
    return _BANNER_WORDS["running"]


def download_banner(percent: Optional[float], done_mb: Optional[float],
                    total_mb: Optional[float]) -> str:
    """The banner while the language model downloads.

    The exception to the one-word rule, and the reason for it: a first-use
    download runs to gigabytes, it is on screen for the whole of it, and no
    other surface reports it — the run card's percentage belongs to a file.
    """
    if percent is None:
        return "Downloading the language model…"
    if done_mb is None or total_mb is None:
        return f"Downloading the language model — {percent:.0f}%"
    return (f"Downloading the language model — {percent:.0f}% "
            f"({done_mb:.0f} of {total_mb:.0f} MB)")


# -- run status ------------------------------------------------------------

_JOB_STATUS_LINES = {
    "loading_model": "Loading model…",
    "redownloading_model": "Re-downloading model (cache was corrupt)…",
    "loading_speaker_model": "Loading speaker identification model…",
    "model_ready": "Model loaded. Ready to transcribe.",
}


def file_line(idx: int, total: int, name: str, retry: bool = False) -> str:
    """The per-file status line. An RTL name embedded in this LTR line
    scrambles without a bidi base, the same as in the title and the queue."""
    line = f"{idx}/{total}: {bidi_name(name)}"
    return f"{line} (retry)" if retry else line


def job_status_line(code: str, idx: Optional[int] = None,
                    total: Optional[int] = None, name: Optional[str] = None,
                    retry: bool = False) -> str:
    # The registry marks the file details optional, so a post without them
    # degrades to the code, per this module's contract.
    if code == "file" and name is not None:
        return file_line(idx, total, name, retry=retry)
    return _JOB_STATUS_LINES.get(code, code)


def clamp_percent(percent) -> float:
    """*percent* as a figure between 0 and 100.

    A value that is not a number at all reads as 0, not as 100. Python's
    min() keeps its first argument when a comparison with NaN fails, so the
    plain clamp turned "no idea" into "finished" — the worst reading of an
    unknown a progress bar can offer.
    """
    try:
        value = float(percent)
    except (TypeError, ValueError):
        return 0.0
    if value != value:  # NaN, which compares false against everything
        return 0.0
    return max(0.0, min(100.0, value))


# -- the queue's statuses --------------------------------------------------

_QUEUE_STATUS = {
    "queued": "Waiting",
    "running": "Transcribing",
    "done": "Done",
    "failed": "Didn’t work",
    "cancelled": "Cancelled",
    # Not an engine status: the run's cancel is in flight and the row it
    # holds says so with the rest of the window.
    "cancelling": "Cancelling…",
    # Not an engine status: the file in hand while the run is paused. The
    # queue still holds it as running; only the word moves.
    "paused": "Paused",
    # Not an engine status: the row whose transcript the pane is showing.
    # The word stays Done — finishing is the fact — and the row's
    # tint alone says the pane is open on it.
    "reading": "Done",
    # Not an engine status either: a file whose length could not be read,
    # which is how the app finds out there is nothing here to transcribe.
    "unreadable": "Can’t be read",
}


def status_text(code: str, phase: str = "") -> str:
    """The word a queue row shows for one of the engine's status codes.

    The running row alone follows the phase: its file spends minutes in the
    speaker pass, and "Transcribing" over all of them is the word for a
    different stage of the work.
    """
    if code == "running" and phase in SPEAKER_PHASES:
        return "Identifying speakers"
    return _QUEUE_STATUS.get(code, code)


def transcript_action(code: str, has_outputs: bool = False) -> str:
    """What a row's Transcript column offers at status *code*.

    A finished file offers the way to the transcripts it produced, and one
    that did not work offers the reason. A row with nothing written has
    nothing to offer.
    """
    if code == "done" and has_outputs:
        return "Show in folder"
    if code == "failed":
        return "See why"
    return ""


# -- the plan card ---------------------------------------------------------

_ACCURACY_ROW = {
    "fast": "As fast as possible",
    "balanced": "Balanced speed and accuracy",
    "quality": "Most accurate",
}

_FORMAT_ROW = {"txt": "Text", "srt": "Subtitles", "json": "Data"}


def language_row(language: str, translate: bool = False) -> str:
    """The language the run reads, and the language it writes.

    One row rather than two: the language spoken and the language written
    are the same question asked twice, and a transcript that comes out in
    English is a fact about the language, not a separate setting.
    """
    if translate:
        return f"{language}, translated to English"
    return language


def accuracy_row(preset: str) -> str:
    """The speed-vs-accuracy choice, as the plan card states it."""
    return _ACCURACY_ROW.get(preset, "Custom settings")


def speakers_row(identify: bool, speakers: int = 0) -> str:
    """Whether the run will label who is speaking, and how many voices.

    A count is only ever part of the answer once labelling is on, so an
    unlabelled run reads the same whatever number is stored behind it.
    """
    if not identify:
        return "No speaker labels"
    if speakers > 0:
        return plural(speakers, "speaker")
    return "Automatic speaker labels"


def formats_row(formats) -> str:
    """The chosen output formats, as the plan card lists them."""
    chosen = [_FORMAT_ROW[f] for f in ("txt", "srt", "json") if f in formats]
    if not chosen:
        return "Nothing — choose a format"
    if len(chosen) == 1:
        return chosen[0]
    return f"{', '.join(chosen[:-1])} and {chosen[-1]}"


def save_to_row(folder_name: str, beside_the_audio: bool) -> str:
    """Where the transcripts will be written."""
    if beside_the_audio:
        return "Next to the audio"
    return folder_name or "Choose a folder"


def readiness_line(language: str, ready: bool, size: Optional[str] = None) -> str:
    """Whether the model this language needs is already on the computer."""
    if ready:
        return f"The {language} model is ready on this computer."
    if size:
        return f"The {language} model downloads {size} on first use."
    return f"The {language} model downloads on first use."


def plan_subtitle(files: int, audio: Optional[str] = None,
                  waiting: bool = False) -> str:
    """The line above the plan card: what a Start would take on.

    *files* counts only what a press would actually run, so a session that
    already holds finished rows says how many are left rather than how many
    the list holds. *waiting* names them as waiting, which is what tells the
    two apart on a queue that has both.
    """
    if files <= 0:
        return "What will happen when you press Start transcription"
    counted = f"{files} file" if files == 1 else f"{files} files"
    if waiting:
        counted += " waiting"
    return f"{counted} · {audio} of audio" if audio else counted


def run_subtitle(idx: int, total: int, name: str) -> str:
    """The line above the run card: which file the run is on.

    An RTL name embedded in this LTR line scrambles without a bidi base,
    the same as in the title and the queue.
    """
    if total <= 1:
        return bidi_name(name)
    return f"File {idx} of {total} · {bidi_name(name)}"


def outcome_subtitle(done: int, total: int) -> str:
    """The same line once the run is over: what it got through."""
    if total == 1:
        return ("The file was transcribed" if done
                else "The file wasn’t transcribed")
    return f"{done} of {total} files transcribed"


# -- the queue's own line --------------------------------------------------

def queue_subtitle(has_transcripts: bool = False, added: int = 0) -> str:
    """The line under "Audio queue": what to do with the list as it stands.

    It teaches the row click only once there is something to click. Naming a
    fresh addition is for a list that already holds transcripts, where the
    new rows would otherwise be lost among the finished ones — on a queue
    being filled for the first time, every row is new and saying so is noise.
    """
    if added > 0 and has_transcripts:
        counted = "One file" if added == 1 else f"{added} files"
        return f"{counted} added — press Start to transcribe them"
    if has_transcripts:
        return "Click a finished file to read its transcript"
    return "Add files or folders to transcribe"


def transcript_meta(length: str, speakers: int = 0) -> str:
    """What the text panel says about the file it is showing, beside its name.

    The speaker count appears only when the run actually labelled speakers:
    it is counted from the labels that came back, never from the number the
    settings asked for.
    """
    if speakers > 0:
        counted = "1 speaker" if speakers == 1 else f"{speakers} speakers"
        return f"{length} · {counted}" if length else counted
    return length


# -- the result card -------------------------------------------------------

def _transcripts(count: int) -> str:
    return "1 transcript" if count == 1 else f"{count} transcripts"


def result_headline(done: int, ended_early: bool,
                    cancelled: bool = False) -> str:
    """The line the card leads with once the run is over.

    The word for an ended run is the word for how it ended: Cancelled for
    the abandon action, Stopped for stop-after-file — the same pair the
    banner uses.
    """
    word = "Cancelled" if cancelled else "Stopped"
    if not done:
        if ended_early:
            return word
        return "No transcripts"
    ready = f"{_transcripts(done)} ready"
    return f"{word} — {ready}" if ended_early else ready


def result_detail(save_to: str, formats: str, not_started: int,
                  beside_the_audio: bool, done: int,
                  ran_for: Optional[str] = None,
                  audio_done: Optional[str] = None) -> str:
    """The line under it: where the transcripts went, and what is left.

    Composed from what the run actually produced — a run that wrote nothing
    must not claim a save. *save_to* is a folder's own name whenever the
    run did not write beside the audio, so it is quoted rather than read as
    part of the sentence. *ran_for* and *audio_done* close the card with
    the run's receipt — this line is the one place the outcome is read,
    so the wall time belongs here.
    """
    left = ""
    if not_started > 0:
        counted, rest = (("1 file was", "it") if not_started == 1
                         else (f"{not_started} files were", "them"))
        left = (f"{counted} not started. Start again to carry on with "
                f"{rest}.")
    where = ("next to the audio" if beside_the_audio
             else f"to “{save_to}”")
    if not done:
        receipt = f" Ran for {ran_for}." if ran_for else ""
        if left:
            return f"{left}{receipt}"
        return f"Nothing was written {where}.{receipt}"
    receipt = (f" {audio_done} of audio in {ran_for}."
               if ran_for and audio_done else "")
    saved = f"Saved {where} as {formats}."
    return f"{saved} {left}{receipt}" if left else f"{saved}{receipt}"


def result_show_button(done: int) -> str:
    """The button that opens the folder the transcripts landed in.

    One label whatever the count: a pronoun that mutates with the
    number dangles the moment the count is zero, and the platforms'
    own idiom names the action without one.
    """
    return "Show in folder"


def failure_strip(names: "list[str]") -> str:
    """The amber strip: what did not work, named while it can be."""
    if not names:
        return ""
    if len(names) == 1:
        return f"{bidi_name(names[0])} could not be transcribed."
    return f"{len(names)} files could not be transcribed."


def run_error_strip(message: str) -> str:
    """The red strip: why a run ended before it reached a file.

    A run that fails while loading or downloading the model names no file,
    so nothing in the queue carries the reason. The message is whatever the
    engine said, and the engine says it in one line followed by the detail
    the log file keeps — so the strip takes the line and leaves the rest.
    """
    first = message.strip().split("\n", 1)[0].strip()
    if not first:
        return "The run stopped. No reason was reported."
    return f"The run stopped: {first}"


def run_summary(done: int, failed: int, cancelled: bool = False,
                stopped: bool = False) -> str:
    if cancelled:
        lead = "Cancelled."
    elif stopped:
        lead = "Stopped after current file."
    else:
        lead = "Finished."
    return f"{lead} Completed: {done}. Failed: {failed}."


# -- the self-test ---------------------------------------------------------

_SELFTEST_TAGS = {"ok": "OK", "warn": "WARN", "fail": "FAIL",
                  "skip": "--"}

_SELFTEST_STEPS = {
    "loading_model": "Loading test model…",
    "transcribing": "Transcribing test clip…",
    "writing_outputs": "Testing output writing…",
    "loading_speaker_model": "Loading speaker model…",
}

_SELFTEST_CHECK_LINES = {
    "audio_missing": "Test audio clip not found",
    "ffmpeg_ok": "ffmpeg is available",
    "ffmpeg_missing": "ffmpeg not found (pre-conversion disabled)",
    "transcribed_no_segments": "Transcription produced text (no segments)",
    "transcribed_nothing": "Transcription produced no output",
    "speakers_not_installed": "Speaker identification not installed "
                              "(optional)",
    "speakers_download_pending": "Speaker identification installed; "
                                 "model will download on first use",
    "speakers_ok": "Speaker identification pipeline loads",
    "cancelled": "Cancelled by user",
}


def selftest_step(code: str) -> str:
    """The status line for the self-test step under way."""
    return _SELFTEST_STEPS.get(code, "")


def selftest_check_text(code: str, params) -> str:
    """One check's sentence, from the code and figures the engine posted."""
    if code in _SELFTEST_CHECK_LINES:
        return _SELFTEST_CHECK_LINES[code]
    if code == "audio_found":
        return f"Test audio clip found ({params['name']})"
    if code == "backend_ok":
        return f"{params['backend']} is installed"
    if code == "backend_missing":
        return f"{params['backend']} is not installed"
    if code == "model_loaded":
        return f"Model loaded on {params['device']}"
    if code == "transcribed":
        return f"Transcription produced {plural(params['count'], 'segment')}"
    if code == "output_folder_unwritable":
        return (f"Cannot write to the output folder: "
                f"{params['folder']} ({params['error']})")
    if code == "outputs_written":
        return f"Output files written ({params['count']} files)"
    if code == "outputs_incomplete":
        return (f"Expected {params['expected']} output files, "
                f"got {params['count']}")
    if code == "speakers_broken":
        return f"Speaker identification broken: {params['error']}"
    if code == "speakers_check_skipped":
        return f"Speaker identification check skipped: {params['error']}"
    return str(params.get("error", code))


def selftest_check_line(status: str, detail: str) -> str:
    return f"[{_SELFTEST_TAGS.get(status, status.upper())}] {detail}"


def selftest_report(checks, passed: bool, elapsed: float) -> str:
    """The full report text: every check's line, and the closing
    sentence when everything passed."""
    lines = [selftest_check_line(c.status,
                                 selftest_check_text(c.code, c.params))
             for c in checks]
    if passed:
        lines.append(f"\nAll checks passed in {elapsed:.1f}s")
    return "\n".join(lines)


def fatal_error_text(code: str) -> str:
    """The sentence for a crashed worker thread, whatever the code."""
    return "Unexpected internal error. The details are in the log file."


# -- the live recorder -----------------------------------------------------

_REC_STATUS_LINES = {
    "vad_loading": "Loading VAD model…",
    "mic_starting": "Starting microphone…",
    "speak_now": "Recording — speak now",
    "model_preparing": "Preparing model — audio is being captured…",
    "model_loading": "Loading transcription model…",
    "transcribing": "Transcribing…",
    "stopped": "Recording stopped",
    "finishing_sentence": "Still finishing the last sentence — it will "
                          "appear here shortly.",
}


def rec_status_line(code: str, spec: Optional[str] = None,
                    percent: Optional[float] = None) -> str:
    if code == "downloading":
        if percent is not None:
            return f"Downloading model: {percent:.0f}%…"
        return f"Downloading model: {spec}…"
    return _REC_STATUS_LINES.get(code, code)


_REC_ERROR_PREFIXES = {
    "model_load_failed": "Model loading failed",
    "vad_error": "VAD error",
    "transcribe_error": "Transcription error",
    "thread_error": "Transcription thread error",
}


def rec_error_text(code: str, error=None) -> str:
    """One recorder error's sentence, from its code and detail."""
    if code == "mic_stalled":
        return ("The microphone has stopped sending audio. Check "
                "that it is still connected, then speak again.")
    if code in _REC_ERROR_PREFIXES:
        return f"{_REC_ERROR_PREFIXES[code]}: {error}"
    if error is not None:
        return str(error)
    return "Unknown error"
