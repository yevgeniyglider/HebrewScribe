"""Display text for the engine's structured events.

Pure functions and tables: an event carries data, and everything a user
reads is composed here, in the ui layer. The tests beside this module pin
the exact strings, so a wording change is a deliberate edit here and
nowhere else.

An unknown code renders as itself rather than raising: a new engine event
must degrade to something visible, never to a dead run.
"""

from typing import Optional

from hebrewscribe.ui.format import bidi_name

# -- phases ----------------------------------------------------------------

_PHASE_LABELS = {
    "transcribing": "Transcribing",
    "transcribing_complete": "Transcribing complete",
    "transcribing_openai": "Transcribing (openai-whisper)",
    "initializing": "Initializing (faster-whisper)",
    "writing_outputs": "Writing outputs",
    "identifying_speakers": "Identifying speakers…",
    "grouping_speakers": "Grouping speakers…",
}


def phase_label(phase: str, idx: Optional[int] = None,
                total: Optional[int] = None) -> str:
    if phase == "preparing":
        return f"Preparing file {idx}/{total}"
    if phase == "retrying":
        return f"Retrying {idx}/{total}"
    return _PHASE_LABELS.get(phase, phase)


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


# -- the queue's statuses --------------------------------------------------

_QUEUE_STATUS = {
    "queued": "Waiting",
    "running": "Transcribing",
    "done": "✓ Done",
    "failed": "Didn’t work",
    "cancelled": "Cancelled",
}


def status_text(code: str) -> str:
    """The word a queue row shows for one of the engine's status codes."""
    return _QUEUE_STATUS.get(code, code)


def transcript_action(code: str, has_outputs: bool = False) -> str:
    """What a row's Transcript column offers at status *code*.

    A finished file offers the way to the transcripts it produced, and one
    that did not work offers the reason. A row with nothing written has
    nothing to offer.
    """
    if code == "done" and has_outputs:
        return "Show"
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


def accuracy_row(preset: str) -> str:
    """The speed-vs-accuracy choice, as the plan card states it."""
    return _ACCURACY_ROW.get(preset, "Custom settings")


def speakers_row(identify: bool) -> str:
    """Whether the run will label who is speaking."""
    return ("Identify who is speaking" if identify
            else "One transcript, no speaker labels")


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


def plan_subtitle(files: int, audio: Optional[str] = None) -> str:
    """The line above the plan card: what a Start would take on."""
    if files <= 0:
        return "What will happen when you press Start transcription"
    counted = f"{files} file" if files == 1 else f"{files} files"
    return f"{counted} · {audio} of audio" if audio else counted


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


def selftest_check_line(status: str, detail: str) -> str:
    return f"[{_SELFTEST_TAGS.get(status, status.upper())}] {detail}"


def selftest_report(checks, passed: bool, elapsed: float) -> str:
    """The full report text: every check's line, and the closing
    sentence when everything passed."""
    lines = [selftest_check_line(c.status, c.detail) for c in checks]
    if passed:
        lines.append(f"\nAll checks passed in {elapsed:.1f}s")
    return "\n".join(lines)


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
