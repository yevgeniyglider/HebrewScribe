"""The transcription engine: model management, batch transcription, speaker
identification, output writing, and the run lifecycle.

Everything under this package is headless — no module here imports tkinter or
anything from :mod:`hebrewscribe.ui`, and a test enforces it. The submodules
are the engine's API; the names re-exported below are the quick-start set for
embedding a run, and importing them costs no engine, no numpy and no torch,
so a consumer can reach them before deciding what to run.
(:mod:`hebrewscribe.core.recorder` is engine code too, but imports numpy at
module scope — reach it by its own name.)
"""

from hebrewscribe.core.engines import Engine, engine_named, installed_engines
from hebrewscribe.core.events import EVENT_KINDS
from hebrewscribe.core.hosts import CancelledByUser, ProgressHost, QueueHost
from hebrewscribe.core.session import FileQueue, TranscriptionSession
from hebrewscribe.core.settings import CONFIG_PATH, load_config, save_config
from hebrewscribe.core.worker import (
    RunOptions,
    SelfTestCheck,
    SelfTestResult,
    TranscriptionResult,
    run_selftest,
    run_transcription_worker,
)

__all__ = [
    "CONFIG_PATH",
    "CancelledByUser",
    "EVENT_KINDS",
    "Engine",
    "FileQueue",
    "ProgressHost",
    "QueueHost",
    "RunOptions",
    "SelfTestCheck",
    "SelfTestResult",
    "TranscriptionResult",
    "TranscriptionSession",
    "engine_named",
    "installed_engines",
    "load_config",
    "run_selftest",
    "run_transcription_worker",
    "save_config",
]
