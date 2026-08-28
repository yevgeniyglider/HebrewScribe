"""Pure utility functions: formatting, paths, config I/O, ffmpeg helpers."""

import importlib.util
import json
import logging
import logging.handlers
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, List, Optional

logger = logging.getLogger("HebrewScribe")


def get_log_dir() -> Path:
    """Return the log directory (~/.hebrewscribe/logs/), creating it if needed.

    The directory is created private to the user. The log records the names of
    the files that were transcribed, so on a shared computer it should not be
    readable by other accounts. Windows takes the directory's permissions from
    the user profile, which is already private, and ignores the mode.
    """
    log_dir = Path.home() / ".hebrewscribe" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    # Applied after mkdir rather than through it, since exist_ok leaves the
    # mode of an existing directory unchanged. Only the log directory is set:
    # its parent also holds the model cache, which a user may want left open.
    # A filesystem that does not support the mode is not a reason to fail.
    try:
        log_dir.chmod(0o700)
    except OSError:
        logger.debug("Could not restrict log directory permissions: %s",
                     log_dir, exc_info=True)
    return log_dir


def get_models_dir() -> Path:
    """Return the app-managed models directory (~/.hebrewscribe/models/),
    creating it if needed."""
    models_dir = Path.home() / ".hebrewscribe" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    return models_dir


def probe_output_dir(out_path: Path) -> None:
    """Confirm a transcript can actually be written here. Raises OSError.

    Creating the folder is not the same question as being allowed to write in
    it, and a read-only folder answers only the second. Asked before the run
    rather than after it, because the alternative is finding out once the
    audio has already been transcribed.

    A real file, not ``os.access``: on Windows that reports the permission
    bits and misses read-only shares and folders whose ACLs deny the write.
    One byte settles whether a file may be created here at all; how much
    room is left for a transcript is a separate question, and only writing
    the transcript answers it.

    Removing the probe is also how the writer learns whether this folder
    lets a file be taken back out of it, which replacing a transcript in one
    step depends on. A folder that keeps it is written to directly instead.

    The name is fixed rather than per-process, because a folder that keeps
    every file keeps this one too: one name means one such file however many
    times the app is opened. Two copies running at once write the same byte
    and each try to remove it, and a removal that finds it already gone
    counts as a removal.
    """
    # Imported here: outputs imports this module, so a top-level import
    # would be a cycle.
    from hebrewscribe.core.outputs import clear_temp_file
    probe = out_path / ".hebrewscribe-write-test"
    try:
        with open(probe, "wb") as fh:
            fh.write(b"\0")
    finally:
        if not clear_temp_file(probe):
            # Written but not removable: writing is what the run needs.
            logger.debug("Could not remove the output-folder probe %s", probe)


def bidi_name(name: str) -> str:
    """Wrap a filename for DISPLAY when its first strong character is RTL.

    Mixed Hebrew + digits + ".ext" names render scrambled under Tk's LTR
    paragraph direction; an RLE…PDF embedding gives the whole name an RTL
    base, matching how Explorer/Finder render it. Display-only — the result
    must never be used as a lookup key or written to disk.
    """
    for ch in name:
        o = ord(ch)
        if 0x0590 <= o <= 0x08FF or 0xFB1D <= o <= 0xFDFF or 0xFE70 <= o <= 0xFEFF:
            # RLE … PDF, then LRM: without the trailing mark, neutrals that
            # FOLLOW the name in a larger LTR string (" (42%)" in the banner)
            # got pulled into the RTL run and rendered scrambled.
            return chr(0x202B) + name + chr(0x202C) + chr(0x200E)
        if (0x41 <= o <= 0x5A) or (0x61 <= o <= 0x7A) or o >= 0xC0:
            return name  # first strong character is LTR
    return name


class _ResilientRotatingFileHandler(logging.handlers.RotatingFileHandler):
    """Rotation that survives another process holding the log file open.

    On Windows a second app instance keeps hebrewscribe.log locked, so the
    stock doRollover's rename raises PermissionError with the stream already
    closed — after which EVERY subsequent record is silently dropped. Keep
    appending unrotated instead; rotation is retried on a later emit once
    the other instance exits.
    """

    def doRollover(self):
        try:
            super().doRollover()
        except OSError:
            if self.stream is None or self.stream.closed:
                self.stream = self._open()


_null_stream = None


def _install_null_streams() -> None:
    """Give the process somewhere to write when it has no console.

    A window-only launch - ``pythonw.exe``, a double-clicked ``.pyw``, an
    application bundle built without a console - leaves ``sys.stdout`` and
    ``sys.stderr`` set to ``None``. A library that writes to them, such as a
    download progress bar drawing to the terminal, then fails on the missing
    ``write``. Pointing the missing stream at the null device makes those
    writes harmless wherever they come from, including libraries that offer no
    way to redirect them. A stream that already exists is left alone, so a
    launch from a terminal keeps its output.
    """
    global _null_stream
    if sys.stdout is not None and sys.stderr is not None:
        return
    if _null_stream is None:
        try:
            _null_stream = open(os.devnull, "w", encoding="utf-8")
        except OSError:
            return
    if sys.stdout is None:
        sys.stdout = _null_stream
    if sys.stderr is None:
        sys.stderr = _null_stream


def setup_logging() -> None:
    """Configure the HebrewScribe logger with console + rotating file handlers.

    Console: INFO level.
    File:    DEBUG level, 2 MB per file, 3 backups (~8 MB max).

    Safe to call multiple times — skips if handlers are already attached.
    """
    # Before the console handler is built, so it is given a stream it can
    # write to on a launch that has no console of its own.
    _install_null_streams()

    root_logger = logging.getLogger("HebrewScribe")
    # Avoid duplicating handlers on repeated calls
    if any(isinstance(h, logging.handlers.RotatingFileHandler) for h in root_logger.handlers):
        return

    root_logger.setLevel(logging.DEBUG)

    # Console handler (INFO)
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
               for h in root_logger.handlers):
        console = logging.StreamHandler()
        console.setLevel(logging.INFO)
        console.setFormatter(logging.Formatter(
            "%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S"
        ))
        root_logger.addHandler(console)

    # Rotating file handler (DEBUG)
    try:
        log_path = get_log_dir() / "hebrewscribe.log"
        file_handler = _ResilientRotatingFileHandler(
            log_path,
            maxBytes=2 * 1024 * 1024,  # 2 MB
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        ))
        root_logger.addHandler(file_handler)
    except Exception:
        # Non-fatal: if we can't write logs, the app still works
        root_logger.warning("Could not set up file logging", exc_info=True)

# Platform-native UI font family.
# Segoe UI on Windows, Helvetica Neue on macOS (SF Pro is not accessible via
# tkinter's Tcl bridge — .AppleSystemFont triggers CoreText warnings),
# generic sans-serif fallback on Linux.
if sys.platform == "win32":
    SYSTEM_FONT = "Segoe UI"
elif sys.platform == "darwin":
    SYSTEM_FONT = "Helvetica Neue"
else:
    SYSTEM_FONT = "sans-serif"


def _bundled_bin(name: str) -> str:
    """Return the full path to a bundled binary (ffmpeg/ffprobe) if running
    inside a PyInstaller bundle, otherwise return the bare name (relies on PATH).
    """
    if getattr(sys, "frozen", False):
        # PyInstaller sets sys._MEIPASS for --onefile, but for --onedir
        # the exe lives in the app folder.  We ship ffmpeg beside the exe.
        app_dir = Path(sys.executable).parent
        # On Windows binaries have .exe extension; on macOS/Linux they don't
        ext = ".exe" if sys.platform == "win32" else ""
        # macOS .app bundle: binary is inside Contents/MacOS, resources
        # are in Contents/Resources (or Contents/Frameworks).  Check the
        # Resources/ffmpeg subfolder first (where we put them in the spec).
        if sys.platform == "darwin":
            resources = app_dir.parent / "Resources"
            for search_dir in [resources / "ffmpeg", resources, app_dir]:
                candidate = search_dir / (name + ext)
                if candidate.exists():
                    return str(candidate)
        # Windows / Linux: check ffmpeg subfolder, then beside the exe
        for search_dir in [app_dir / "ffmpeg", app_dir]:
            candidate = search_dir / (name + ext)
            if candidate.exists():
                return str(candidate)
    return name  # fall back to system PATH


def _selftest_audio_path() -> Optional[Path]:
    """Return the path to the bundled self-test audio clip.

    When running from source, it lives in tests/fixtures/.
    When running from a PyInstaller bundle, it's in the app directory
    (or macOS Resources folder).
    """
    filename = "speech_6s.wav"
    # PyInstaller bundle
    if getattr(sys, "frozen", False):
        app_dir = Path(sys.executable).parent
        # sys._MEIPASS points to _internal/ in one-dir mode
        meipass = Path(getattr(sys, "_MEIPASS", app_dir))
        if sys.platform == "darwin":
            resources = app_dir.parent / "Resources"
            for d in [resources, meipass, app_dir]:
                p = d / filename
                if p.exists():
                    return p
        for d in [meipass, app_dir, app_dir / "tests" / "fixtures"]:
            p = d / filename
            if p.exists():
                return p
        return None
    # Running from source: this file sits at hebrewscribe/core/utils.py, so
    # the repository root is three levels up.
    src_root = Path(__file__).parent.parent.parent
    p = src_root / "tests" / "fixtures" / filename
    return p if p.exists() else None


def plural(n: int, word: str, suffix: str = "s") -> str:
    """Render a count with its noun: ``plural(1, "file")`` -> ``"1 file"``.

    The single helper for user-visible counts. Irregular nouns take an explicit
    suffix; when the stem itself changes, format the string directly rather
    than passing a partial word.
    """
    return f"{n} {word}{suffix if n != 1 else ''}"


def shorten(text: str, limit: int) -> str:
    """Trim *text* to *limit* characters, ending on a word boundary.

    An ellipsis is appended only when characters were removed, so text that
    fits is returned unchanged. The result never exceeds *limit*: the ellipsis
    is counted, and a word longer than the limit is cut rather than dropped.
    """
    text = text.strip()
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    kept = text[:limit - 1]
    if not text[limit - 1].isspace():
        # The cut fell inside a word: back off to the preceding space, unless
        # that would leave less than half the limit.
        cut_at = kept.rfind(" ")
        if cut_at > limit // 2:
            kept = kept[:cut_at]
    return kept.rstrip() + "…"


def download_percent(downloaded: object, total: object) -> Optional[float]:
    """How far a download has got, as a percentage, or None if unknowable.

    None is returned whenever no honest figure exists: a total that is
    missing, zero, or not a number. The result is clamped to 0-100, because a
    transfer that resumes can report more bytes than the total it was given.
    """
    try:
        total_f = float(total or 0)
        downloaded_f = float(downloaded or 0)
    except (TypeError, ValueError):
        return None
    if total_f <= 0:
        return None
    return max(0.0, min(100.0, downloaded_f / total_f * 100))


# Extensions are only a UI convenience filter (file dialog, drag-and-drop,
# folder scan). When ffmpeg is installed, the real gate is ffprobe finding an
# audio stream (validate_audio_file); without it nothing is checked before
# decoding. Video containers are fine: audio is extracted during
# pre-conversion.
AUDIO_EXTENSIONS = {
    ".mp3", ".wav", ".m4a", ".mp4", ".mpeg", ".mpga", ".webm", ".ogg", ".flac", ".aac", ".wma", ".mkv",
    ".opus", ".aiff",
    ".mov", ".avi", ".wmv", ".mpg", ".m4v", ".3gp", ".flv",
}

LANGUAGE_OPTIONS = [
    "he", "en", "ru", "fr", "pl", "zh",
]

# Human-readable labels for the language dropdown.
# The value stored/used internally is still the ISO code.
LANGUAGE_DISPLAY = {
    "he":   "Hebrew",
    "en":   "English",
    "ru":   "Russian",
    "fr":   "French",
    "pl":   "Polish",
    "zh":   "Chinese",
}

OUTPUT_FORMATS = ["txt", "srt", "json"]

# Phase label for the speaker-identification pass. Shared so the worker, the
# diarization progress hook and the GUI all name the phase identically — the
# GUI keys the preview placeholder on an exact match.
PHASE_IDENTIFYING_SPEAKERS = "Identifying speakers…"

# Phase label for the final stage of the speaker pass. Distinct from the label
# above, which the GUI matches exactly: this one appears only on progress
# events.
PHASE_GROUPING_SPEAKERS = "Grouping speakers…"


def load_json(path: Path, default):
    if not path.exists():
        return default
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        # Transient I/O failure (lock, permissions): the file may be perfectly
        # valid — leave it alone so a later read can succeed.
        logger.warning("Could not read %s", path, exc_info=True)
        return default
    except UnicodeDecodeError:
        raw = None  # not text — corrupt content, back it up below
    if raw is not None:
        try:
            return json.loads(raw)
        except ValueError:
            logger.warning("Failed to parse JSON from %s", path, exc_info=True)
    # Corrupt content: preserve the file — the next save_json would otherwise
    # overwrite it with defaults, silently destroying its contents.
    try:
        backup = path.with_name(path.name + ".corrupt.bak")
        path.replace(backup)
        logger.warning("Backed up unreadable JSON to %s", backup)
    except OSError:
        logger.warning("Could not back up %s", path, exc_info=True)
    return default


def save_json(path: Path, payload) -> None:
    try:
        # Write-then-rename so a crash mid-write can't truncate the file
        # (os.replace is atomic on both POSIX and Windows).
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)
    except Exception:
        logger.warning("Failed to save JSON to %s", path, exc_info=True)


def is_package_available(module_name: str) -> bool:
    """Report whether *module_name* imports, by importing it.

    This is the strict answer: a package whose files are present but whose
    native libraries fail to load reports False, which is why the second
    clause is a bare Exception — a broken binary raises OSError, not
    ImportError. It costs whatever the import costs, seconds for a
    transcription engine, so keep it off any path a window is waiting on.
    """
    try:
        __import__(module_name)
        return True
    except ImportError:
        return False
    except Exception:
        logger.debug("Unexpected error checking for package %s", module_name, exc_info=True)
        return False


def is_package_installed(module_name: str) -> bool:
    """Report whether *module_name* can be located, without executing it.

    Milliseconds where is_package_available takes seconds, because nothing is
    imported. It answers the weaker question — the package is on the path, not
    that it works — so use it where the answer only decides what to show, and
    leave the strict check to the code that actually needs the package.

    A dotted name imports its parent package, which raises when the parent is
    absent; a name that resolves to no loader raises ValueError.
    """
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError):
        return False
    except Exception:
        logger.debug("Unexpected error locating package %s", module_name, exc_info=True)
        return False


def run_command(cmd, *, timeout=None,
                on_poll: Optional[Callable[[], None]] = None,
                poll_seconds: float = 0.25, **kwargs):
    """Run *cmd* to completion and return its CompletedProcess.

    Without *on_poll* this is subprocess.run. With one, the command runs
    through Popen and *on_poll* is called about four times a second while it
    works; whatever it raises stops the command, and the child is ended before
    that exception travels on. That is how a conversion taking minutes answers
    Cancel in a fraction of a second rather than only when it finishes.

    The waiting happens inside communicate(), which keeps draining stdout and
    stderr, so a command that prints steadily never fills a pipe and stalls.
    """
    if on_poll is None:
        return subprocess.run(cmd, timeout=timeout, **kwargs)
    deadline = None if timeout is None else time.monotonic() + timeout
    on_poll()  # nothing is started for a caller that is already finished
    proc = subprocess.Popen(cmd, **kwargs)
    try:
        while True:
            wait_for = poll_seconds
            if deadline is not None:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise subprocess.TimeoutExpired(cmd, timeout)
                wait_for = min(poll_seconds, left)
            try:
                stdout, stderr = proc.communicate(timeout=wait_for)
            except subprocess.TimeoutExpired:
                pass
            else:
                return subprocess.CompletedProcess(cmd, proc.returncode,
                                                   stdout, stderr)
            on_poll()
    except BaseException:
        _end_process(proc)
        raise


def _end_process(proc) -> None:
    """Kill *proc* and wait for it, so the files it held are released.

    The commands run this way are single binaries that start no children of
    their own, so ending the process ends the work. Waiting matters because
    the caller goes on to delete the file the command was writing.
    """
    if proc.poll() is None:
        try:
            proc.kill()
        except OSError:
            logger.debug("Could not stop %s", proc.args, exc_info=True)
    try:
        proc.communicate(timeout=5)
    except Exception:
        logger.debug("Gave up waiting for %s", proc.args, exc_info=True)


def _tool_available(name: str) -> bool:
    """True when the bundled or PATH copy of *name* runs and reports a version.

    ffmpeg and ffprobe are installed and can fail independently, so each is
    checked separately rather than one standing in for the other.
    """
    try:
        completed = subprocess.run(
            [_bundled_bin(name), "-version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return completed.returncode == 0
    except Exception:
        logger.debug("%s not found or not working", name, exc_info=True)
        return False


def ffmpeg_available() -> bool:
    return _tool_available("ffmpeg")


def ffprobe_available() -> bool:
    return _tool_available("ffprobe")


def probe_duration_seconds(path: Path) -> Optional[float]:
    """Length of the audio in *path*, in seconds, or None if it cannot be read.

    Queries the first audio stream and the container in a single ffprobe call
    and prefers the stream. A video track can run longer than the audio it
    carries, and callers size transcription work, which follows the audio.
    Containers that report no stream duration print "N/A", so the container
    value is the fallback.
    """
    try:
        completed = subprocess.run(
            [
                _bundled_bin("ffprobe"),
                "-v", "error",
                "-select_streams", "a:0",
                "-show_entries", "stream=duration:format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=15,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if completed.returncode == 0:
            # ffprobe prints the stream section before the format section, so
            # the first value that parses is the stream's where one exists.
            for raw in (completed.stdout or "").splitlines():
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    value = float(raw)
                except ValueError:
                    continue  # "N/A" where the stream carries no duration
                if value > 0:
                    return value
    except Exception:
        logger.debug("ffprobe failed for %s", path, exc_info=True)

    try:
        if path.suffix.lower() == ".wav":
            import wave
            with wave.open(str(path), "rb") as wf:
                frames = wf.getnframes()
                rate = wf.getframerate()
                if rate > 0:
                    return frames / float(rate)
    except Exception:
        logger.debug("WAV duration fallback failed for %s", path, exc_info=True)

    return None


def _open_path(path: Path) -> None:
    """Open a file or folder using the OS default handler. Cross-platform."""
    import sys as _sys
    if _sys.platform == "win32":
        os.startfile(str(path))  # type: ignore[attr-defined]
    elif _sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


def format_timestamp(seconds: float) -> str:
    if seconds is None:
        seconds = 0.0
    total_ms = int(round(seconds * 1000))
    hours = total_ms // 3_600_000
    minutes = (total_ms % 3_600_000) // 60_000
    secs = (total_ms % 60_000) // 1000
    ms = total_ms % 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def format_hms(seconds: Optional[float]) -> str:
    if seconds is None or seconds < 0:
        return "--:--"
    whole = int(seconds)
    h = whole // 3600
    m = (whole % 3600) // 60
    s = whole % 60
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def progress_bar_text(percent: float, width: int = 14) -> str:
    """Render a compact unicode progress bar with sub-character resolution.

    Uses Unicode block elements for smooth 1/8-character granularity:
    \u2588 (full), \u2589-\u258f (7/8..1/8), \u2591 (empty).
    """
    if percent < 0:
        return ""
    percent = min(100.0, percent)
    # Total units = width * 8 (each character has 8 sub-steps)
    total_units = width * 8
    filled_units = int(round(percent / 100.0 * total_units))
    full_chars = filled_units // 8
    remainder = filled_units % 8
    # Sub-character blocks: index 0=empty, 1=\u258f(1/8), ... 7=\u2589(7/8)
    _PARTIALS = ["", "\u258f", "\u258e", "\u258d", "\u258c", "\u258b", "\u258a", "\u2589"]
    partial = _PARTIALS[remainder] if remainder > 0 else ""
    empty = width - full_chars - (1 if partial else 0)
    bar = "\u2588" * full_chars + partial + "\u2591" * max(0, empty)
    return f"{bar} {percent:.0f}%"


def safe_stem(path: Path) -> str:
    stem = path.stem.strip()
    if not stem or stem.startswith("."):
        return "transcript"
    return stem


def unique_stem(source_file: Path, out_dir: Path, formats: List[str],
                used_stems: set, overwrite: bool = False) -> str:
    """Return a stem for this file's output files.

    By default nothing already on disk is ever replaced: a stem that would
    collide gets a suffix, so re-running a batch into the same folder leaves
    the earlier transcripts untouched.

    With *overwrite* set, files left by an earlier run are replaced instead —
    but two files inside the *same* batch still cannot share a stem, or the
    second would silently destroy the first. So *used_stems* is honoured
    either way; only what is already on disk is treated as replaceable.
    """
    base = safe_stem(source_file)

    def _collides(candidate: str) -> bool:
        if candidate.lower() in used_stems:
            return True
        if overwrite:
            return False
        for fmt in formats:
            if (out_dir / f"{candidate}.{fmt}").exists():
                return True
        return False

    if not _collides(base):
        used_stems.add(base.lower())
        return base

    parent_name = source_file.parent.name.strip()
    if parent_name:
        candidate = f"{base}_{parent_name}"
        if not _collides(candidate):
            used_stems.add(candidate.lower())
            return candidate

    counter = 2
    while True:
        suffix = f"{parent_name}_{counter}" if parent_name else str(counter)
        candidate = f"{base}_{suffix}"
        if not _collides(candidate):
            used_stems.add(candidate.lower())
            return candidate
        counter += 1
