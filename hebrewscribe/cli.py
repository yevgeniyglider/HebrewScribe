"""The command-line entry point.

With no arguments this opens the application window, exactly as before.
``hebrewscribe transcribe`` runs a batch from the terminal instead — it
imports only the engine, so it works wherever the core's dependencies do,
graphical session or not.

Exit codes: 0 all files transcribed; 1 something failed; 2 the environment
cannot run at all (bad usage, or no transcription engine installed);
130 cancelled from the keyboard.
"""

import argparse
import queue
import sys
import threading
import time
from pathlib import Path
from typing import List, Optional

from hebrewscribe.core.models import (
    FASTER_WHISPER_MODELS, KNOWN_MODELS, RECOMMENDED_MODEL,
)
from hebrewscribe.core.utils import (
    AUDIO_EXTENSIONS, LANGUAGE_OPTIONS, OUTPUT_FORMATS, download_percent,
    setup_logging,
)
from hebrewscribe.core.worker import RunOptions, run_transcription_worker

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_ENVIRONMENT = 2
EXIT_CANCELLED = 130


class _CliHost:
    """The queue-tier host a terminal batch runs against."""

    def __init__(self, paths: List[str]) -> None:
        self.events: "queue.Queue" = queue.Queue()
        self.pause_event = threading.Event()
        self.pause_event.set()
        self.cancel_requested = False
        self.stop_requested = False
        self._files = list(paths)
        self._started = 0

    def post_event(self, kind: str, **payload) -> None:
        self.events.put((kind, payload))

    def next_file(self) -> Optional[str]:
        if not self._files:
            return None
        self._started += 1
        return self._files.pop(0)

    def run_total(self) -> int:
        return max(1, self._started + len(self._files))


def _default_model(language: str) -> str:
    """The repository the given language resolves to when none is named."""
    wanted = RECOMMENDED_MODEL.get(language)
    for repo in FASTER_WHISPER_MODELS:
        if KNOWN_MODELS.get(repo, {}).get("friendly") == wanted:
            return repo
    return FASTER_WHISPER_MODELS[0]


def _backend_or_exit() -> str:
    """The installed engine's name, or a message and exit code 2."""
    import importlib.util
    if importlib.util.find_spec("faster_whisper") is not None:
        return "faster-whisper"
    if importlib.util.find_spec("whisper") is not None:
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
                        "(default: the language's recommended model)")
    t.add_argument("--formats", default="txt,srt",
                   help="comma-separated output formats: "
                        f"{','.join(OUTPUT_FORMATS)} (default: txt,srt)")
    t.add_argument("--diarize", action="store_true",
                   help="identify speakers and label the transcript")
    t.add_argument("--speakers", type=int, default=0, metavar="N",
                   help="expected speaker count (default: detect)")
    t.add_argument("--overwrite", action="store_true",
                   help="replace transcripts that already exist")
    return parser


def _validate(args) -> List[str]:
    paths = []
    for raw in args.paths:
        p = Path(raw)
        if not p.is_file():
            print(f"Not a file: {raw}", file=sys.stderr)
            raise SystemExit(EXIT_FAILED)
        if p.suffix.lower() not in AUDIO_EXTENSIONS:
            print(f"Not a supported audio or video type: {raw}",
                  file=sys.stderr)
            raise SystemExit(EXIT_FAILED)
        paths.append(str(p))
    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    bad = [f for f in formats if f not in OUTPUT_FORMATS]
    if bad or not formats:
        print(f"Unknown output format: {', '.join(bad) or '(none)'}",
              file=sys.stderr)
        raise SystemExit(EXIT_ENVIRONMENT)
    args.format_list = formats
    return paths


def _render(kind: str, payload: dict, state: dict) -> None:
    """One terse line per meaningful event; progress stays on one line."""
    if kind == "file_started":
        print(f"[{payload['idx']}/{payload['total']}] {payload['name']}")
    elif kind == "file_finished":
        print(f"    done: {Path(payload['path']).name}")
    elif kind == "file_failed":
        print(f"    {payload.get('status', 'failed').lower()}: "
              f"{Path(payload['path']).name}", file=sys.stderr)
        detail = payload.get("error_message")
        if detail:
            print(f"    {detail.splitlines()[0]}", file=sys.stderr)
    elif kind == "download_start":
        print(f"Downloading model {payload['repo_id']}…")
    elif kind == "download_progress":
        pct = download_percent(payload.get("downloaded"), payload.get("total"))
        now = time.monotonic()
        if pct is not None and now - state.get("dl_last", 0.0) >= 1.0:
            state["dl_last"] = now
            print(f"  {pct:.0f}%")
    elif kind == "log" and payload.get("level") == "warning":
        print(payload["message"], file=sys.stderr)
    elif kind == "failed":
        print(payload["message"].splitlines()[0], file=sys.stderr)
        state["fatal"] = True
    elif kind == "done":
        state["done"] = payload


def _run_transcribe(args) -> int:
    paths = _validate(args)
    backend = _backend_or_exit()
    language = args.language
    model_spec = args.model or _default_model(language)
    out_dir = Path(args.output_dir) if args.output_dir else \
        Path(paths[0]).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    opts = RunOptions(
        backend=backend,
        model_spec=model_spec,
        output_dir=str(out_dir),
        language=language,
        task="transcribe",
        device="auto",
        compute_type="auto",
        beam_size=5,
        vad_filter=True,
        condition_on_previous_text=True,
        batch_size=0,
        formats=args.format_list,
        diarize=args.diarize,
        num_speakers=max(0, args.speakers),
        diarize_device="auto",
        overwrite_outputs=args.overwrite,
    )

    host = _CliHost(paths)
    total = host.run_total()
    worker = threading.Thread(
        target=run_transcription_worker, args=(host, opts, total),
        daemon=True)
    worker.start()

    state: dict = {}
    interrupted = 0
    # The main thread drains with a timeout so Ctrl+C is seen promptly on
    # Windows, where a blocking Queue.get cannot be interrupted.
    while worker.is_alive() or not host.events.empty():
        try:
            try:
                kind, payload = host.events.get(timeout=0.2)
            except queue.Empty:
                continue
            _render(kind, payload, state)
        except KeyboardInterrupt:
            interrupted += 1
            if interrupted > 1:
                print("\nForced quit.", file=sys.stderr)
                return EXIT_CANCELLED
            host.cancel_requested = True
            host.pause_event.set()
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
