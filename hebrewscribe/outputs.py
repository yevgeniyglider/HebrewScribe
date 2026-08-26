"""Output file writers: txt, srt, json."""

import json
import os
import tempfile
import time
from pathlib import Path
from typing import List, Optional

from hebrewscribe.utils import format_timestamp

# A rename over a file another program is holding open is retried briefly
# before the writer gives up on it; those holders release in milliseconds.
_REPLACE_ATTEMPTS = 5
_REPLACE_RETRY_SECONDS = 0.05


def write_atomic(out_path: Path, text: str) -> None:
    """Write *text* to *out_path*, leaving the old file intact on failure.

    Writing straight to the destination empties it before the first byte of
    the replacement lands, so a full disk or a lost network share turned
    "replace the old transcript" into "lose the old transcript". The new text
    goes to a temporary file in the same folder — the same folder because a
    rename across volumes is not atomic — and only a completed write is
    renamed over the original.
    """
    out_path = Path(out_path)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(out_path.parent), prefix=out_path.name + ".", suffix=".part")
    tmp = Path(tmp_name)
    try:
        # No newline= argument, so the same translation Path.write_text did:
        # transcripts keep the line endings of the platform they were made on,
        # and this change stays invisible in the files themselves.
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        _match_permissions(tmp, out_path)
        _replace_or_overwrite(tmp, out_path, text)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def _match_permissions(tmp: Path, out_path: Path) -> None:
    """Give *tmp* the permissions the finished file is meant to carry.

    A temporary file is created readable by its owner alone, and the rename
    carries that mode across to the transcript. On macOS and Linux a
    transcript is an ordinary readable file, so the mode of the file being
    replaced is reused, and 644 stands in when there is no such file.
    """
    try:
        mode = os.stat(out_path).st_mode & 0o7777
    except OSError:
        mode = 0o644
    try:
        os.chmod(tmp, mode)
    except OSError:
        # A filesystem with no permission bits to set. The write itself is
        # what the transcript needs.
        pass


def _replace_or_overwrite(tmp: Path, out_path: Path, text: str) -> None:
    """Rename *tmp* over *out_path*, falling back to writing in place.

    Renaming over a file needs delete access to it, which a scanner, a search
    indexer or a sync client can hold open without granting — while allowing
    the plain write this app used before. Those holders let go within
    milliseconds, so the rename is retried briefly first; if it still cannot
    be done, the text is written straight to the destination, exactly as it
    was written before. That gives up the all-or-nothing guarantee for the
    one case where the alternative is failing a file that used to succeed.
    """
    for attempt in range(_REPLACE_ATTEMPTS):
        try:
            os.replace(tmp, out_path)
            return
        except OSError:
            if attempt == _REPLACE_ATTEMPTS - 1:
                break
            time.sleep(_REPLACE_RETRY_SECONDS)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(text)
    try:
        tmp.unlink()
    except OSError:
        pass


def format_speaker_transcript(segments: List[dict], speakers: dict) -> str:
    """Render segments as speaker-labeled, turn-grouped paragraphs.

    Consecutive same-speaker segments group into one paragraph:

        דובר 1:
        <text of the speaker's turn>

        דובר 2:
        ...

    Segments whose speaker is None form unlabeled paragraphs — text is never
    dropped. This is the canonical rendering that write_txt writes. The GUI
    builds the same paragraphs, with the same labels and the same blank-line
    separation, as segments stream in; it keeps each segment on its own line
    where this joins a turn into one run of text, so that a growing paragraph
    never has to be re-laid-out mid-run.
    """
    paragraphs = []
    group_speaker = object()  # sentinel != any real value on first iteration
    for seg in segments:
        seg_text = (seg.get("text") or "").strip()
        if not seg_text:
            continue
        speaker = seg.get("speaker")
        if speaker == group_speaker and paragraphs:
            paragraphs[-1][1].append(seg_text)
        else:
            paragraphs.append((speaker, [seg_text]))
            group_speaker = speaker
    lines = []
    for speaker, texts in paragraphs:
        body = " ".join(texts)
        label = speakers.get(speaker) if speaker is not None else None
        if label:
            lines.append(f"{label}:\n{body}")
        else:
            lines.append(body)
    return "\n\n".join(lines).strip()


def write_txt(out_path: Path, text: str,
              segments: Optional[List[dict]] = None,
              speakers: Optional[dict] = None) -> None:
    """Write the plain-text transcript.

    Without speaker data the output is exactly the historical format (the
    joined transcript text). With speakers, the turn-grouped rendering of
    format_speaker_transcript().
    """
    if not speakers or not segments:
        write_atomic(out_path, text.strip() + "\n")
        return
    write_atomic(out_path,
                  format_speaker_transcript(segments, speakers) + "\n")


def write_srt(out_path: Path, segments: List[dict],
              speakers: Optional[dict] = None) -> None:
    """Write an SRT subtitle file.

    With speaker data, each cue's text line is prefixed with the display
    label as plain text ("דובר 1: שלום"). Never emits WebVTT <v> voice tags —
    they are not valid SRT and players handle them inconsistently.
    """
    lines = []
    for idx, seg in enumerate(segments, start=1):
        text = (seg.get("text") or "").strip()
        if speakers:
            label = speakers.get(seg.get("speaker"))
            if label:
                text = f"{label}: {text}"
        lines.append(str(idx))
        lines.append(f"{format_timestamp(seg['start'])} --> {format_timestamp(seg['end'])}")
        lines.append(text)
        lines.append("")
    write_atomic(out_path, "\n".join(lines).strip() + "\n")


def write_json(out_path: Path, source_file: str, backend: str, model: str,
               result: dict) -> None:
    """Write a full JSON transcript with metadata.

    When diarization ran, each segment carries the raw engine speaker id in
    "speaker" and the display label in "speaker_label", and the raw-id → label
    map lands in meta["speakers"] (via the generic meta sweep). Without
    diarization the payload is byte-identical to the historical format.
    """
    segments = result.get("segments", [])
    speakers = result.get("speakers")
    if speakers:
        enriched = []
        for seg in segments:
            seg = dict(seg)
            if seg.get("speaker") is not None:
                label = speakers.get(seg["speaker"])
                if label:
                    seg["speaker_label"] = label
            enriched.append(seg)
        segments = enriched
    payload = {
        "source_file": source_file,
        "backend": backend,
        "model": model,
        "language": result.get("language"),
        "text": result.get("text", ""),
        "segments": segments,
        "meta": {k: v for k, v in result.items()
                 if k not in {"text", "segments", "raw"}},
    }
    write_atomic(out_path, json.dumps(payload, ensure_ascii=False, indent=2))
