"""The event registry: every kind the engine can post, and its payload.

Events are string kinds with keyword payloads — the wire format between the
engine and whoever hosts it. This module is the single list of what can come
out of ``post_event`` (and the recorder's event callback): a kind that is not
registered here must not be posted, and a registered kind must carry at least
its required keys on every post. Both halves are enforced — statically by
``tests/core/test_events.py``, and at runtime by the test suite's mock host,
which rejects unregistered kinds and missing keys.

``REQUIRED_KEYS`` names the keys present on every post of a kind;
``OPTIONAL_KEYS`` the keys a post may add. A host must tolerate optional keys
being absent and unknown optional keys never appear — extending a payload
means extending the registry in the same change.
"""

from typing import Dict, FrozenSet

# --- Batch worker ----------------------------------------------------------
LOG = "log"                            # a line for the log file
JOB_STATUS = "job_status"              # one-line run status for the banner
CURRENT_FILE = "current_file"          # the file now being worked on
CURRENT_PROGRESS = "current_progress"  # per-file progress figures
FILE_STARTED = "file_started"          # a file left the queue and began
FILE_FINISHED = "file_finished"        # a file completed successfully
FILE_FAILED = "file_failed"            # a file ended in an error
OVERALL_PROGRESS = "overall_progress"  # whole-batch progress figures
PREVIEW = "preview"                    # transcript text as it streams
SPEAKERS_DETECTED = "speakers_detected"  # speaker count, once known
PAUSED = "paused"                      # the worker is sitting in a pause
RESUMED = "resumed"                    # the pause ended (always paired)
DONE = "done"                          # the batch ended (however it ended)
FAILED = "failed"                      # the whole run failed fatally
FATAL_ERROR = "fatal_error"            # the worker thread itself crashed
DOWNLOAD_START = "download_start"      # a model download began
DOWNLOAD_PROGRESS = "download_progress"  # bytes moved so far
DOWNLOAD_DONE = "download_done"        # the download completed
SELFTEST_PROGRESS = "selftest_progress"  # the current self-test step, as a code

# --- Live recorder ---------------------------------------------------------
REC_STATUS = "rec_status"              # one-line recorder status
REC_LEVEL = "rec_level"                # microphone level, 0.0-1.0
REC_TEXT = "rec_text"                  # the accumulated dictation text
REC_ERROR = "rec_error"                # a recorder error, as a code
REC_STOPPED = "rec_stopped"            # the recorder finished shutting down

REQUIRED_KEYS: Dict[str, FrozenSet[str]] = {
    LOG: frozenset({"message"}),
    JOB_STATUS: frozenset({"code"}),
    CURRENT_FILE: frozenset({"name", "phase", "path"}),
    CURRENT_PROGRESS: frozenset({"path", "phase", "percent",
                                 "elapsed", "speed", "eta"}),
    # No "n of N": which file this is, and how many the run covers, are read
    # off the queue by whoever renders them. Fixing them at file start
    # would leave them wrong the moment the queue changed.
    FILE_STARTED: frozenset({"path", "name", "duration", "phase"}),
    FILE_FINISHED: frozenset({"path", "language", "audio_seconds"}),
    FILE_FAILED: frozenset({"path", "status"}),
    OVERALL_PROGRESS: frozenset({"value"}),
    PREVIEW: frozenset({"text"}),
    SPEAKERS_DETECTED: frozenset({"count"}),
    PAUSED: frozenset(),
    RESUMED: frozenset(),
    DONE: frozenset({"done_count", "failed_count", "cancelled", "stopped"}),
    FAILED: frozenset({"message"}),
    FATAL_ERROR: frozenset({"code"}),
    DOWNLOAD_START: frozenset({"repo_id"}),
    DOWNLOAD_PROGRESS: frozenset({"downloaded", "total", "file_desc"}),
    DOWNLOAD_DONE: frozenset({"repo_id"}),
    SELFTEST_PROGRESS: frozenset({"step"}),
    REC_STATUS: frozenset({"code"}),
    REC_LEVEL: frozenset({"level"}),
    REC_TEXT: frozenset({"text", "language"}),
    REC_ERROR: frozenset({"code"}),
    REC_STOPPED: frozenset(),
}

OPTIONAL_KEYS: Dict[str, FrozenSet[str]] = {
    LOG: frozenset({"level"}),
    JOB_STATUS: frozenset({"name", "retry"}),
    CURRENT_FILE: frozenset({"language"}),
    # processed/total seconds are OMITTED by the diarization pass so the
    # batch-ETA audio accounting is not double-counted. "step" names the
    # stage inside the speaker pass ("segmentation"/"embeddings"), for a
    # host that wants to say what the pass is doing right now.
    CURRENT_PROGRESS: frozenset({"processed_seconds", "total_seconds",
                                 "step"}),
    # The transcripts the run wrote for this file, so a consumer can reveal
    # them: the collision rule may have renamed one, and only the run knows.
    FILE_FINISHED: frozenset({"outputs"}),
    FILE_FAILED: frozenset({"error_message"}),
    PREVIEW: frozenset({"new_turn", "speaker_label", "segment_advance"}),
    REC_STOPPED: frozenset({"finished"}),
    REC_STATUS: frozenset({"spec", "percent"}),
    # The diagnostic detail behind the code, for the frontend to show.
    REC_ERROR: frozenset({"error"}),
}

EVENT_KINDS: FrozenSet[str] = frozenset(REQUIRED_KEYS)
