"""The command-line entry point.

With no arguments this opens the application window.
``hebrewscribe transcribe`` runs a batch from the terminal instead — it
imports only the engine, so it works wherever the core's dependencies do,
graphical session or not.

Exit codes: 0 all files transcribed; 1 something failed; 2 the environment
cannot run at all (bad usage, an unusable output folder, or no
transcription engine installed); 130 cancelled from the keyboard.
"""

import argparse
import logging
import queue
import sys
import time
from pathlib import Path
from typing import List, Optional

from hebrewscribe.core.events import (
    DONE, DOWNLOAD_PROGRESS, DOWNLOAD_START, FAILED, FATAL_ERROR,
    FILE_FAILED, FILE_FINISHED, FILE_STARTED, LOG,
)
from hebrewscribe.core.models import (
    FASTER_WHISPER_MODELS, OPENAI_DEFAULT_MODEL, RECOMMENDED_MODEL,
)
from hebrewscribe.core.session import (
    FAILED as STATUS_FAILED, FileQueue, TranscriptionSession,
)
from hebrewscribe.core.settings import DEFAULT_PRESET, SPEED_PRESETS
from hebrewscribe.core.utils import (
    AUDIO_EXTENSIONS, LANGUAGE_OPTIONS, OUTPUT_FORMATS, download_percent,
    is_package_installed, probe_output_dir, setup_logging,
)
from hebrewscribe.core.worker import RunOptions

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_ENVIRONMENT = 2
EXIT_CANCELLED = 130


def _default_model(language: str, backend: str) -> str:
    """The model the given engine loads when none is named.

    faster-whisper follows the per-language recommendation. openai-whisper
    has no recommended entry — its models are named directly — so it has
    a single default of its own.
    """
    if backend == "openai-whisper":
        return OPENAI_DEFAULT_MODEL
    return RECOMMENDED_MODEL.get(language) or FASTER_WHISPER_MODELS[0]


def _backend_or_exit() -> str:
    """The installed engine's name, or a message and exit code 2."""
    if is_package_installed("faster_whisper"):
        return "faster-whisper"
    if is_package_installed("whisper"):
        return "openai-whisper"
    print('No transcription engine is installed. Install one with:\n'
          '  pip install "hebrewscribe[faster]"', file=sys.stderr)
    raise SystemExit(EXIT_ENVIRONMENT)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hebrewscribe",
        description="HebrewScribe — run with no arguments to open the "
                    "application window.")
    sub = parser.add_subparsers(dest="command")
    t = sub.add_parser("transcribe",
                       help="transcribe audio files from the terminal")
    t.add_argument("paths", nargs="+", metavar="PATH",
                   help="audio or video files to transcribe")
    t.add_argument("-o", "--output-dir", metavar="DIR",
                   help="where the transcripts go "
                        "(default: beside the first file)")
    t.add_argument("-l", "--language", default="he",
                   choices=LANGUAGE_OPTIONS,
                   help="spoken language (default: he)")
    t.add_argument("-m", "--model", metavar="SPEC",
                   help="model repository id or local path "
                        "(default: picked for the language and the "
                        "installed engine)")
    t.add_argument("--formats", default="txt,srt",
                   help="comma-separated output formats: "
                        f"{','.join(OUTPUT_FORMATS)} (default: txt,srt)")
    t.add_argument("--diarize", action="store_true",
                   help="identify speakers and label the transcript")
    t.add_argument("--speakers", type=int, default=0, metavar="N",
                   help="expected speaker count, used with --diarize "
                        "(default: detect)")
    t.add_argument("--overwrite", action="store_true",
                   help="replace transcripts that already exist")
    return parser


def _validate(args) -> List[str]:
    paths = []
    for raw in args.paths:
        p = Path(raw)
        # Everything checked here is bad usage, and shares the code the
        # docstring gives it. Exit 1 belongs to a run that started and did
        # not finish; a script that cannot tell the two apart has to guess.
        if not p.is_file():
            print(f"Not a file: {raw}", file=sys.stderr)
            raise SystemExit(EXIT_ENVIRONMENT)
        if p.suffix.lower() not in AUDIO_EXTENSIONS:
            print(f"Not a supported audio or video type: {raw}",
                  file=sys.stderr)
            raise SystemExit(EXIT_ENVIRONMENT)
        paths.append(str(p))
    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    bad = [f for f in formats if f not in OUTPUT_FORMATS]
    if bad or not formats:
        print(f"Unknown output format: {', '.join(bad) or '(none)'}",
              file=sys.stderr)
        raise SystemExit(EXIT_ENVIRONMENT)
    if args.speakers < 0:
        print("The speaker count cannot be negative.", file=sys.stderr)
        raise SystemExit(EXIT_ENVIRONMENT)
    if args.speakers and not args.diarize:
        # Refused rather than ignored: the count only steers the speaker
        # pass, and a run that silently drops an option cannot be trusted
        # from a script.
        print("--speakers needs --diarize; without it no speakers are "
              "identified.", file=sys.stderr)
        raise SystemExit(EXIT_ENVIRONMENT)
    args.format_list = formats
    return paths


def _render(kind: str, payload: dict, state: dict, files) -> None:
    """One terse line per meaningful event; progress stays on one line.

    *files* is the run's queue, which is where "n of N" is read from: the
    event says which file began, and the queue says where that sits.
    """
    if kind == FILE_STARTED:
        print(f"[{files.run_index()}/{files.run_total()}] {payload['name']}")
    elif kind == FILE_FINISHED:
        print(f"    done: {Path(payload['path']).name}")
    elif kind == FILE_FAILED:
        print(f"    {payload.get('status', STATUS_FAILED)}: "
              f"{Path(payload['path']).name}", file=sys.stderr)
        detail = payload.get("error_message")
        if detail:
            print(f"    {detail.splitlines()[0]}", file=sys.stderr)
    elif kind == DOWNLOAD_START:
        print(f"Downloading model {payload['repo_id']}…")
    elif kind == DOWNLOAD_PROGRESS:
        pct = download_percent(payload.get("downloaded"), payload.get("total"))
        now = time.monotonic()
        if pct is not None and now - state.get("dl_last", 0.0) >= 1.0:
            state["dl_last"] = now
            print(f"  {pct:.0f}%")
    elif kind == LOG:
        if payload.get("level") == "warning":
            print(payload["message"], file=sys.stderr)
        # Everything the engine logs — a failed file's traceback included —
        # goes to the log file, at a level the console handler stays quiet
        # for; the terminal keeps its one line per event.
        logging.getLogger("HebrewScribe").debug("%s", payload["message"])
    elif kind == FAILED:
        print(payload["message"].splitlines()[0], file=sys.stderr)
        logging.getLogger("HebrewScribe").debug("%s", payload["message"])
        state["fatal"] = True
    elif kind == FATAL_ERROR:
        line = "Unexpected internal error. The details are in the log file."
        print(line, file=sys.stderr)
        logging.getLogger("HebrewScribe").debug("%s", line)
        state["fatal"] = True
    elif kind == DONE:
        state["done"] = payload


def _run_transcribe(args) -> int:
    # The same rotating log file the window writes: a failure's traceback
    # must be readable after the run, whichever way it was started.
    setup_logging()
    paths = _validate(args)
    backend = _backend_or_exit()
    language = args.language
    model_spec = args.model or _default_model(language, backend)
    out_dir = Path(args.output_dir) if args.output_dir else \
        Path(paths[0]).parent
    # Settle the folder before any audio is read: creating it is not the
    # same question as being allowed to write in it.
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        probe_output_dir(out_dir)
    except OSError as e:
        # A pre-flight refusal, like every check in _validate: the run has
        # not started, so it shares their exit code.
        print(f"Cannot write to the output folder: {out_dir}\n"
              f"{e.strerror or e}", file=sys.stderr)
        raise SystemExit(EXIT_ENVIRONMENT)

    opts = RunOptions(
        backend=backend,
        model_spec=model_spec,
        output_dir=str(out_dir),
        language=language,
        task="transcribe",
        device="auto",
        compute_type="auto",
        formats=args.format_list,
        diarize=args.diarize,
        num_speakers=args.speakers,
        diarize_device="auto",
        overwrite_outputs=args.overwrite,
        # The default preset's tuning, exactly as the window applies it.
        **SPEED_PRESETS[DEFAULT_PRESET],
    )

    # The batch runs against the same queue and session the application
    # uses, so a worker crash surfaces as an event rather than a dead run.
    files = FileQueue()
    for p in paths:
        files.add(p)
    events: "queue.Queue" = queue.Queue()
    session = TranscriptionSession(
        files, lambda kind, payload: events.put((kind, payload)))
    session.start(opts)

    state: dict = {}
    interrupted = 0
    # The main thread drains with a timeout so Ctrl+C is seen promptly on
    # Windows, where a blocking Queue.get cannot be interrupted.
    while session.is_running() or not events.empty():
        try:
            try:
                kind, payload = events.get(timeout=0.2)
            except queue.Empty:
                continue
            _render(kind, payload, state, files)
        except KeyboardInterrupt:
            interrupted += 1
            if interrupted > 1:
                print("\nForced quit.", file=sys.stderr)
                return EXIT_CANCELLED
            session.cancel()
            print("\nCancelling — finishing the current safe point. "
                  "Press Ctrl+C again to force quit.", file=sys.stderr)

    done = state.get("done")
    if state.get("fatal") or done is None:
        return EXIT_FAILED
    print(f"Completed: {done['done_count']}. Failed: {done['failed_count']}.")
    if done.get("cancelled"):
        return EXIT_CANCELLED
    return EXIT_FAILED if done["failed_count"] else EXIT_OK


def _launch_gui() -> int:
    # Imported only here: the terminal path must work with no display and
    # without tkinter installed at all.
    setup_logging()
    from hebrewscribe.ui.app import main as gui_main
    gui_main()
    return EXIT_OK


def main(argv: Optional[List[str]] = None) -> int:
    # A console code page that cannot encode a Hebrew file name must not
    # end the batch: the status line degrades to replacement characters
    # instead. Windows consoles and redirected output can both default to
    # a legacy code page.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(errors="replace")
            except (ValueError, OSError):
                pass
    argv = list(sys.argv[1:]) if argv is None else list(argv)
    if not argv:
        return _launch_gui()
    args = _build_parser().parse_args(argv)
    if args.command != "transcribe":
        return _launch_gui()
    try:
        return _run_transcribe(args)
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        return EXIT_CANCELLED


if __name__ == "__main__":
    raise SystemExit(main())
