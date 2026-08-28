"""The transcription engine: model management, batch transcription, speaker
identification, output writing, and the run lifecycle.

Everything under this package is headless — no module here imports tkinter or
anything from :mod:`hebrewscribe.ui`, and a test enforces it. The names
re-exported below are the surface the rest of the application builds on.
"""

from hebrewscribe.core.worker import (
    CancelledByUser,
    RunOptions,
    SelfTestResult,
    WorkerHost,
    run_selftest,
    run_transcription_worker,
)

__all__ = [
    "CancelledByUser",
    "RunOptions",
    "SelfTestResult",
    "WorkerHost",
    "run_selftest",
    "run_transcription_worker",
]
