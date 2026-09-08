"""Transcription worker: model loading, transcription backends, output writing.

This module contains all transcription logic, decoupled from the GUI.
Communication with the GUI happens through the host protocols in
core/hosts.py: a batch run needs a QueueHost, single-file work only a
ProgressHost.
"""

import atexit
import importlib
import logging
import os
import shutil
import subprocess
import tempfile
import threading
import time
import traceback
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from hebrewscribe.core import engines
from hebrewscribe.core.hosts import (
    CancelledByUser, ProgressHost, QueueHost, check_for_cancel, wait_if_paused,
)
from hebrewscribe.core.hw import cuda_available
from hebrewscribe.core.models import is_hub_repo_id
from hebrewscribe.core.utils import (
    _bundled_bin, _selftest_audio_path, ffmpeg_available,
    ffprobe_available, plural,
    probe_duration_seconds, read_wave_file, safe_stem, unique_stem,
)
from hebrewscribe.core.outputs import write_txt, write_srt, write_json
from hebrewscribe.core.session import CANCELLED, FAILED

logger = logging.getLogger("HebrewScribe")


@dataclass
class RunOptions:
    backend: str
    model_spec: str
    output_dir: str
    language: str
    task: str
    device: str
    compute_type: str
    beam_size: int
    vad_filter: bool
    condition_on_previous_text: bool
    batch_size: int
    formats: List[str]
    # Diarization fields default off: RunOptions is also constructed by
    # app.get_run_options and run_selftest — defaults keep old call sites valid.
    diarize: bool = False
    num_speakers: int = 0        # 0 = auto-detect
    diarize_device: str = "auto"  # "auto" | "cpu" (macOS device preference)
    # Off by default: replacing a transcript cannot be undone, so the safe
    # behaviour is the one nobody has to ask for.
    overwrite_outputs: bool = False


@dataclass
class TranscriptionResult:
    """One file's finished transcription, as the engine hands it back.

    ``payload_extra`` carries the backend-specific keys exactly as the
    backend composed them; :meth:`to_payload` reassembles the mapping the
    output writers consume, so the published JSON metadata never shifts
    when this object grows a field.
    """

    text: str
    segments: List[dict]
    language: Optional[str]
    # Raw-speaker-id -> display label, in first-appearance order; None when
    # speaker identification did not run.
    speakers: Optional[dict] = None
    payload_extra: Optional[Dict[str, object]] = None

    def to_payload(self) -> dict:
        payload = {"text": self.text, "segments": self.segments,
                   "language": self.language, **(self.payload_extra or {})}
        if self.speakers is not None:
            payload["speakers"] = self.speakers
        return payload


# ---------------------------------------------------------------------------
# Option validation
# ---------------------------------------------------------------------------

def _validate_opts(opts: RunOptions) -> None:
    """Validate RunOptions fields early, before any heavy work."""
    engines.engine_named(opts.backend)  # raises for a name the app lacks
    if not opts.model_spec:
        raise ValueError("model_spec must not be empty")
    if opts.beam_size < 1:
        raise ValueError(f"beam_size must be >= 1, got {opts.beam_size}")
    if not opts.formats:
        raise ValueError("formats must contain at least one output format")
    if opts.num_speakers < 0:
        raise ValueError(f"num_speakers must be >= 0, got {opts.num_speakers}")
    out_dir = Path(opts.output_dir)
    if not out_dir.is_dir():
        raise ValueError(f"output_dir does not exist: {opts.output_dir}")


# ---------------------------------------------------------------------------
# Audio pre-conversion
# ---------------------------------------------------------------------------

_PRECONVERT_DIR: Optional[str] = None
_preconvert_lock = threading.Lock()


def _get_preconvert_dir() -> str:
    global _PRECONVERT_DIR
    with _preconvert_lock:
        if _PRECONVERT_DIR is None or not Path(_PRECONVERT_DIR).exists():
            _PRECONVERT_DIR = tempfile.mkdtemp(prefix="whisper_preconvert_")
        return _PRECONVERT_DIR


def validate_audio_file(path: Path) -> None:
    """Check that a file exists, is non-empty, and looks like a valid audio file.

    Raises ValueError with a human-readable message on failure.
    """
    if not path.exists():
        raise ValueError(f"File not found: {path}")
    if not path.is_file():
        raise ValueError(f"Not a file: {path}")
    size = path.stat().st_size
    if size == 0:
        raise ValueError(f"File is empty (0 bytes): {path.name}")
    # Minimum plausible audio size: even a 1-second mono 8kHz WAV is ~16 KB.
    # Files under 128 bytes are almost certainly corrupt headers or placeholders.
    if size < 128:
        raise ValueError(
            f"File too small to be valid audio ({size} bytes): {path.name}")
    # Verify the file is actually decodable. The gate tests ffprobe itself,
    # since an installation may provide ffmpeg without it.
    if ffprobe_available():
        try:
            completed = subprocess.run(
                [
                    _bundled_bin("ffprobe"),
                    "-v", "error",
                    "-select_streams", "a:0",
                    "-show_entries", "stream=codec_type",
                    "-of", "csv=p=0",
                    str(path),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=15,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if completed.returncode != 0:
                stderr = completed.stderr.strip()
                raise ValueError(
                    f"Cannot read audio from {path.name}: "
                    f"{stderr[:200] if stderr else 'ffprobe returned an error'}")
            if "audio" not in (completed.stdout or ""):
                raise ValueError(
                    f"No audio stream found in {path.name}. "
                    f"The file may be corrupt or not an audio file.")
        except subprocess.TimeoutExpired:
            logger.warning("ffprobe timed out validating %s, proceeding anyway", path.name)
        except ValueError:
            raise  # re-raise our own ValueErrors
        except Exception:
            logger.debug("ffprobe validation failed for %s, proceeding anyway",
                         path.name, exc_info=True)


def _preconvert_name(source: Path) -> str:
    """Temp-file name for *source*. One definition, so the writer and the
    cleanup can never disagree about which file belongs to which source."""
    return f"{safe_stem(source)}_{hash(str(source)) & 0xFFFFFFFF:08x}.wav"


def _wav_needs_conversion(path: Path) -> bool:
    """Whether a WAV must go through ffmpeg before the engine can take it.

    The engine is handed samples read by read_wave_file, which takes 16 kHz
    16-bit PCM only, so a float, 24-bit or differently sampled WAV is
    converted first like any other format. A file that cannot be opened at
    all is left to the validation that reports it.
    """
    try:
        with wave.open(str(path), "rb") as wf:
            return wf.getsampwidth() != 2 or wf.getframerate() != 16000
    except OSError:
        return False
    except (wave.Error, EOFError):
        return True


def preconvert_audio(source: Path) -> Path:
    """Convert audio to 16 kHz mono 16-bit WAV for the transcription engine.

    A WAV already in that shape is returned as it is. Any other file is
    converted when ffmpeg is available, and returned unchanged when it is
    not, for the engine's own decoder.
    """
    if source.suffix.lower() == ".wav" and not _wav_needs_conversion(source):
        return source
    if not ffmpeg_available():
        return source
    out_dir = _get_preconvert_dir()
    out_path = Path(out_dir) / _preconvert_name(source)
    if out_path.exists():
        return out_path
    # ffmpeg writes to a .part file that is renamed into place only on success.
    # A timeout or error leaves a *prefix* of the audio on disk, under a RIFF
    # header still holding the streaming placeholder length; if that ever
    # landed at out_path the cache check above would hand it to Whisper on the
    # next call for this source (the retry after model-cache recovery, or
    # "Retry failed" in the same session) and transcribe minutes of a
    # multi-hour recording without any error. Renaming last means a partial
    # file can never be mistaken for a finished one, even if deleting it fails.
    part_path = out_path.with_name(out_path.name + ".part")
    try:
        completed = subprocess.run(
            [
                _bundled_bin("ffmpeg"), "-y", "-i", str(source),
                "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
                "-f", "wav",  # explicit: the .part suffix hides the container
                str(part_path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=120,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if completed.returncode == 0 and part_path.exists():
            os.replace(str(part_path), str(out_path))
            logger.debug("Pre-converted %s -> %s", source.name, out_path.name)
            return out_path
    except Exception:
        logger.debug("Audio pre-conversion failed for %s", source, exc_info=True)
    try:
        part_path.unlink(missing_ok=True)
    except OSError:
        logger.debug("Could not remove partial pre-conversion: %s", part_path,
                     exc_info=True)
    return source


def discard_preconverted(source: Path) -> None:
    """Delete the converted copy of *source*, if this run made one.

    A converted file is a 16 kHz mono 16-bit WAV — about 32 KB per second of
    audio, so a long queue would otherwise hold gigabytes in the temp folder
    for the length of the run. The atexit sweep covers a clean exit; this
    keeps the folder small while the batch is still going.

    Called once the file is finished with, never between an attempt and its
    retry: the retry reuses this exact file.
    """
    if _PRECONVERT_DIR is None:
        return
    out_path = Path(_PRECONVERT_DIR) / _preconvert_name(source)
    for candidate in (out_path, out_path.with_name(out_path.name + ".part")):
        try:
            candidate.unlink(missing_ok=True)
        except OSError:
            logger.debug("Could not remove pre-converted file: %s", candidate,
                         exc_info=True)


def _cleanup_preconvert_dir() -> None:
    if _PRECONVERT_DIR and Path(_PRECONVERT_DIR).exists():
        try:
            shutil.rmtree(_PRECONVERT_DIR, ignore_errors=True)
        except Exception:
            pass


atexit.register(_cleanup_preconvert_dir)


def _auto_batch_size(device_str: str) -> int:
    """Pick a batch_size based on available device memory."""
    actual_device = device_str
    if actual_device == "auto":
        try:
            import torch
            actual_device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            actual_device = "cpu"

    if actual_device == "cpu":
        return 1

    try:
        import torch
        if torch.cuda.is_available():
            # mem_get_info reports free bytes directly, which is the only
            # figure the thresholds below use.
            free_mem = torch.cuda.mem_get_info(0)[0]
            free_gb = free_mem / (1024 ** 3)
            if free_gb >= 6:
                return 16
            elif free_gb >= 3:
                return 8
            elif free_gb >= 1.5:
                return 4
            else:
                return 1
    except Exception:
        logger.debug("GPU memory detection failed, batch_size=1", exc_info=True)

    return 1


# ---------------------------------------------------------------------------
# Model corruption detection & recovery
# ---------------------------------------------------------------------------

def _is_ct2_corruption_error(exc: Exception) -> bool:
    """Return True if *exc* looks like a CTranslate2 model-data corruption error.

    Two families are matched:

    1. **Inference-time JSON errors** — CTranslate2 uses the nlohmann/json C++
       library internally.  When a model file is truncated or corrupt, the C++
       layer raises a RuntimeError whose message contains the
       ``json.exception.type_error`` family.

    2. **Load-time "Unable to open file" errors** — raised by
       ``ctranslate2.models.Whisper.__init__`` when ``model.bin`` is missing or
       has a binary format incompatible with the installed ctranslate2 version.
       This happens after a ctranslate2 major-version upgrade (e.g. building the
       installer against Python 3.14 bundles a newer ctranslate2 that cannot
       read a model.bin written by an older version).  Re-downloading forces
       huggingface_hub to fetch files compatible with the current library.

       A merely locked ``model.bin`` gives this same message, so
       :func:`_locked_model_bin` re-checks before anything is deleted.

    3. **Load-time "is incomplete" errors** — raised when ``model.bin`` exists
       but is shorter than its header claims (download killed, disk full,
       antivirus truncation).  CTranslate2 reports the byte offset it could not
       reach rather than a JSON or open failure, so this needs its own match.
    """
    if not isinstance(exc, RuntimeError):
        return False
    msg = str(exc)
    return (
        "json.exception.type_error" in msg
        or "Unable to open file" in msg
        or "is incomplete" in msg
    )


# What counts as a usable weight file is model detection's rule; the
# recovery path here holds the same line rather than a second copy of it.
from hebrewscribe.core.models import MIN_MODEL_BIN_BYTES as _MIN_MODEL_BIN_BYTES

# Files required in a CTranslate2 Whisper model directory.
_CT2_REQUIRED_FILES = (
    "model.bin",
    "config.json",
    "tokenizer.json",
)


def _model_bin_status(model_dir: Path) -> tuple[bool, str]:
    """Check whether *model_dir* looks like a readable CT2 Whisper model.

    Returns ``(ok, detail)``.  ``ok`` is True only when required files exist,
    ``model.bin`` is readable, and its size is plausible.
    """
    if not model_dir.is_dir():
        return False, f"not a directory: {model_dir}"

    missing = [name for name in _CT2_REQUIRED_FILES
               if not (model_dir / name).exists()]
    if missing:
        return False, f"missing files: {', '.join(missing)}"

    model_bin = model_dir / "model.bin"
    try:
        size = model_bin.stat().st_size
    except OSError as exc:
        return False, f"cannot stat model.bin: {exc}"

    if size < _MIN_MODEL_BIN_BYTES:
        return False, f"model.bin too small ({size} bytes) — download incomplete?"

    try:
        with open(model_bin, "rb") as fh:
            header = fh.read(16)
        if not header:
            return False, "model.bin is empty / unreadable"
    except OSError as exc:
        return False, f"cannot read model.bin: {exc}"

    return True, f"model.bin ok ({size} bytes)"


def _discard_short_model_bin(model_dir: Path) -> bool:
    """Delete ``model.bin`` in *model_dir* if it is present but too short.

    huggingface_hub returns early for any file that already exists on disk —
    it compares presence, not length — so a truncated weight file survives a
    re-download and the caller is told the fetch succeeded.  Removing it first
    makes the retry fetch the file for real.

    Only a *short* file is removed.  A full-size file that merely cannot be
    opened (antivirus, backup, another process) is left alone: deleting a
    complete model over a transient lock is exactly the damage this code path
    exists to avoid.  Returns True if a file was deleted.
    """
    model_bin = model_dir / "model.bin"
    try:
        if model_bin.stat().st_size >= _MIN_MODEL_BIN_BYTES:
            return False
        # Wherever symlinks work (macOS, Linux, Windows with Developer Mode)
        # the snapshot entry only points at ``blobs/<etag>``, which holds the
        # real bytes.  Removing the pointer alone leaves the short blob behind
        # and hf_hub_download re-links it without transferring anything, so
        # the retry "succeeds" over the same truncated file.  On Windows
        # without symlinks the blob was moved here, and there is nothing else
        # to remove.
        blob = model_bin.resolve() if model_bin.is_symlink() else None
        model_bin.unlink()
        if blob is not None and blob.is_file():
            blob.unlink()
    except OSError:
        logger.debug("Could not discard short model.bin: %s", model_bin,
                     exc_info=True)
        return False
    logger.warning("Discarded truncated model.bin: %s", model_bin)
    return True


def _locked_model_bin(cache_dir: Path) -> Optional[Path]:
    """Return a ``model.bin`` under *cache_dir* that exists but won't open.

    A locked file and a corrupt one raise the same CTranslate2 error, but only
    the lock clears by itself. So only ``PermissionError`` counts as locked;
    anything else falls through to the normal purge.

    Limits: scans every revision, not just the one that failed, and reads only
    the first 16 bytes.
    """
    snapshots = cache_dir / "snapshots"
    if snapshots.is_dir():
        try:
            revisions = sorted(snapshots.iterdir())
        except OSError:
            return None
    else:
        # No snapshots/ level: model.bin may sit directly under cache_dir.
        revisions = [cache_dir]

    for revision in revisions:
        model_bin = revision / "model.bin"
        try:
            if not model_bin.is_file():
                continue
            with open(model_bin, "rb") as fh:
                fh.read(16)
        except PermissionError:
            return model_bin
        except OSError:
            continue
    return None


def _is_cache_repo_dir(candidate: Path, roots: List[Path]) -> bool:
    """True when *candidate* is a repository directory of one of *roots*.

    A HuggingFace cache holds its repositories as direct children of the cache
    root — ``<root>/models--org--name`` — so that is the shape this accepts. A
    directory that carries a ``models--`` name further down the tree is not
    part of the cache, and callers use this answer to decide what may be
    deleted.

    Both sides are resolved before being compared, because the two are recorded
    differently: model detection stores resolved paths, while
    :func:`get_cache_dirs` returns roots as they are configured. A cache
    reached through a symbolic link — a relocated cache, for example — would
    otherwise fail to match its own root, leaving those installations without
    recovery from a damaged model.
    """
    try:
        parent = candidate.resolve().parent
    except OSError:
        return False
    for root in roots:
        try:
            if parent == root.resolve():
                return True
        except OSError:
            continue
    return False


def _find_hf_cache_dir(model_spec: str) -> Optional[Path]:
    """Locate the HuggingFace cache directory for *model_spec*.

    Returns the ``models--org--name`` directory if found, or ``None`` if the
    model is outside the HF cache (user-managed directory — we won't touch it).

    Two resolution paths:

    1. **Hub ID** (e.g. ``ivrit-ai/whisper-large-v3-turbo-ct2``):
       Derive ``models--ivrit-ai--whisper-large-v3-turbo-ct2`` and search known
       HF cache roots.
    2. **Local path** already inside a HF cache (e.g.
       ``…/models--ivrit-ai--whisper-large-v3-turbo-ct2/snapshots/abc123``):
       Walk up the path looking for a parent whose name starts with
       ``models--``, and confirm it belongs to a cache root before returning it.

    Both paths answer only with a repository directory of a known cache root,
    which is what lets the callers treat the result as safe to delete. A model
    the user manages themselves resolves to ``None``, and the caller reports
    that the cache could not be located rather than removing anything.
    """
    from hebrewscribe.core.models import get_cache_dirs

    spec = model_spec.strip()
    roots = get_cache_dirs()

    # --- Path 1: hub ID ---
    is_hub_id = (
        "/" in spec
        and not Path(spec).is_absolute()
        and spec.count("/") == 1
        and not Path(spec).exists()
    )
    if is_hub_id:
        dir_name = "models--" + spec.replace("/", "--")
        for root in roots:
            candidate = root / dir_name
            if candidate.is_dir():
                return candidate
        return None

    # --- Path 2: local path inside HF cache ---
    p = Path(spec)
    for parent in (p, *p.parents):
        if parent.name.startswith("models--"):
            if _is_cache_repo_dir(parent, roots):
                return parent
            # Named like a cache repository but outside every root: the model
            # is user-managed, and nothing here may be removed.
            return None

    return None


def cached_model_dir(model_spec: str) -> Optional[Path]:
    """Return the HuggingFace cache directory holding *model_spec*, if any.

    Only a directory inside a known cache root qualifies. A model the user
    manages themselves is never reported, so nothing offers to remove it.
    """
    cache_dir = _find_hf_cache_dir(model_spec)
    if cache_dir is not None and cache_dir.is_dir():
        return cache_dir
    return None


def delete_cached_model(model_spec: str) -> Optional[int]:
    """Remove *model_spec* from the HuggingFace cache. Returns bytes freed.

    Removes the whole ``models--org--name`` directory rather than the snapshot
    inside it. Wherever symlinks work, a snapshot entry only points at
    ``blobs/<etag>``, which holds the real bytes, so deleting the snapshot frees
    almost nothing; on Windows without symlink privileges the blob was moved
    into the snapshot instead. Only the repository directory covers both.

    Returns ``None`` — and reports nothing to the caller — when there is
    nothing to remove, when the model sits outside a known cache root, or when
    the directory survives the attempt. A locked file is ordinary here, so the
    size is measured first and the outcome checked afterwards: the caller may
    state the space freed only when it actually was. ``0`` means the directory
    is gone but its size could not be measured, which is a removal and not a
    failure; ``None`` is reserved for a removal that did not happen.
    """
    from hebrewscribe.core.models import dir_size_bytes

    cache_dir = cached_model_dir(model_spec)
    if cache_dir is None:
        return None

    freed = dir_size_bytes(cache_dir)
    shutil.rmtree(str(cache_dir), ignore_errors=True)
    if cache_dir.exists():
        logger.warning("Cached model could not be fully removed: %s", cache_dir)
        return None
    logger.info("Removed cached model %s (%s bytes)", cache_dir, freed)
    return freed if freed is not None else 0


def _purge_and_reload(host: ProgressHost, opts: RunOptions):
    """Delete a corrupt model cache, re-download, and reload.

    Returns ``(model, resolved_device)`` — same as :func:`load_model`.
    Raises if the cache directory cannot be found (model is user-managed),
    if ``model.bin`` is only locked rather than corrupt, or if re-download /
    reload fails.
    """
    cache_dir = _find_hf_cache_dir(opts.model_spec)
    if cache_dir is None:
        raise RuntimeError(
            f"Cannot locate HuggingFace cache for '{opts.model_spec}'. "
            f"Manual recovery required: delete the cached model and restart."
        )

    # A locked model.bin looks exactly like a corrupt one. Never purge it.
    locked = _locked_model_bin(cache_dir)
    if locked is not None:
        host.post_event(
            "log", level="warning",
            message=("Model file could not be opened — nothing was deleted, "
                     "the cache was left alone."))
        logger.warning("Refusing to purge; model.bin is unreadable: %s", locked)
        raise RuntimeError(
            f"'{locked}' exists but this app is not allowed to open it. "
            f"Another program may be holding it (backup, cloud sync, "
            f"antivirus), or its permissions may have changed. The model "
            f"cache was left untouched. Wait a moment and start the run "
            f"again; if it keeps happening, delete {cache_dir} manually "
            f"and restart."
        )

    host.post_event("log",
                     message=f"Model cache appears corrupt. "
                             f"Deleting {cache_dir} and re-downloading…")
    host.post_event("job_status", code="redownloading_model")

    shutil.rmtree(str(cache_dir), ignore_errors=True)
    logger.warning("Purged corrupt model cache: %s", cache_dir)

    # Clear stale batched-pipeline references.
    _batched_pipeline_cache.clear()

    model, device = load_model(host, opts)
    host.post_event("log", message=f"Model reloaded on device: {device}")
    return model, device


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

# How long a download's byte total must stand still before a percentage
# taken against it is reported. Long enough for every file in a snapshot to
# be counted, short enough to be invisible against a multi-gigabyte transfer.
_TOTAL_SETTLE_SECONDS = 1.0


def make_progress_tqdm(on_progress):
    """Build the progress class every model download must be given.

    huggingface_hub draws a terminal progress bar unless it is handed one of
    these, and that bar writes to ``sys.stderr`` — which is ``None`` in the
    packaged app, where the download then fails instead of running. So every
    call into ``snapshot_download`` passes ``tqdm_class=`` from here, and the
    bytes go to *on_progress(downloaded, total, description)* instead of to a
    console that isn't there.

    The returned class covers the tqdm surface huggingface_hub's ``thread_map``
    touches: the class-level lock pair, the description setters, and the
    iterator and context-manager protocols.
    """
    progress_lock = threading.Lock()

    class _ProgressTqdm:
        _lock = progress_lock

        def __init__(self, iterable=None, *args, **kwargs):
            # huggingface_hub hands this class two different jobs: a bar it
            # only calls update() on, and a wrapper around the generator that
            # collects the per-file downloads. The second one is the only
            # thing that retrieves those downloads' results, so the iterable
            # is kept and really iterated — short-circuiting it would let
            # every per-file failure pass silently and leave a half-fetched
            # model reported as complete.
            self._iterable = iterable
            self.total = kwargs.get("total", 0) or 0
            self.desc = kwargs.get("desc", "")
            self.n = kwargs.get("initial", 0) or 0
            self.pos = kwargs.get("position", 0)
            self.disable = kwargs.get("disable", False)
            self._last_post = 0.0
            # A total handed over at construction is the whole download. One
            # that grows afterwards is still being counted, and is tracked here
            # so update() can withhold a figure taken against a fraction of it.
            self._settled_total = self.total
            self._total_changed_at = None

        # --- Class-level lock API required by tqdm.contrib.concurrent ---
        @classmethod
        def get_lock(cls):
            return cls._lock

        @classmethod
        def set_lock(cls, lock):
            cls._lock = lock

        # --- Instance methods ---
        def update(self, n=1):
            if self.disable:
                return
            self.n += n
            now = time.monotonic()
            # huggingface_hub shares one byte bar across the files of a
            # snapshot and adds each file's size to the total as that file's
            # metadata arrives. Until every file has been counted the total is
            # a fraction of the download, and a percentage taken against it
            # reads far too high - a small file that registers first can finish
            # and report the whole model as complete. So the figure is held
            # back until the total has stood still for a moment, which is why
            # the first report arrives shortly after the transfer starts.
            if self.total != self._settled_total:
                self._settled_total = self.total
                self._total_changed_at = now
                return
            if (self._total_changed_at is not None
                    and now - self._total_changed_at < _TOTAL_SETTLE_SECONDS):
                return
            if now - self._last_post < 0.25 and self.n < self.total:
                return
            self._last_post = now
            on_progress(self.n, self.total, self.desc)

        def set_description(self, desc="", refresh=True):
            self.desc = desc or ""

        def set_description_str(self, desc="", refresh=True):
            self.desc = desc or ""

        def display(self, msg=None, pos=None):
            pass

        def moveto(self, n):
            pass

        def clear(self, nolock=False):
            pass

        def refresh(self, nolock=False, lock_args=None):
            pass

        def reset(self, total=None):
            self.n = 0
            if total is not None:
                self.total = total

        def close(self):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

        def __iter__(self):
            # Deliberately no update() here: the byte-counting bar is the one
            # that reports progress, and adding this bar's file counts to the
            # same callback would interleave two different scales.
            return iter(() if self._iterable is None else self._iterable)

    return _ProgressTqdm


def load_model(host: ProgressHost, opts: RunOptions):
    """Load the model *opts* names, with the engine *opts* names.

    Returns ``(model, resolved_device)``.
    """
    return engines.engine_named(opts.backend).load(host, opts)


def load_openai_whisper(host: ProgressHost, opts: RunOptions):
    """Load an openai-whisper model. Returns (model, resolved_device).

    The library fetches a model it does not have by itself, so a name is
    handed to it as it is. ``auto`` resolves to CUDA, then Apple's GPU,
    then the CPU.
    """
    import whisper
    device = opts.device
    if device == "auto":
        try:
            import torch
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        except Exception:
            logger.debug("torch not available, falling back to CPU", exc_info=True)
            device = "cpu"
    host.post_event("log", message=f"Loading openai-whisper model: {opts.model_spec}")
    model = whisper.load_model(opts.model_spec, device=device)
    return model, device


def load_faster_whisper(host: ProgressHost, opts: RunOptions):
    """Load a faster-whisper model. Returns (model, resolved_device).

    A hub repository id is fetched into the hub cache first, with progress
    posted to the host; anything else is a folder handed to the library as
    it is. ``auto`` resolves to CUDA or the CPU — CTranslate2 has no MPS
    path, so on Apple Silicon it runs on the CPU with int8 acceleration —
    and ``auto`` precision follows the device.
    """
    import faster_whisper
    device = opts.device
    if device == "auto":
        device = "cuda" if cuda_available() else "cpu"

    compute_type = opts.compute_type
    if compute_type == "auto":
        compute_type = "float16" if device == "cuda" else "int8"

    model_path = opts.model_spec
    if is_hub_repo_id(opts.model_spec):
        model_path = _download_with_progress(host, opts.model_spec)

    # Shorten model spec for log display (full path shown only in debug log)
    _display_spec = opts.model_spec
    if len(_display_spec) > 60 or os.sep in _display_spec:
        _p = Path(_display_spec)
        for _part in _p.parts:
            if _part.startswith("models--"):
                _display_spec = _part.replace("models--", "").replace("--", "/", 1)
                break
        else:
            _display_spec = _p.name
    host.post_event("log", message=f"Loading faster-whisper model: {_display_spec}")
    model = faster_whisper.WhisperModel(model_path, device=device, compute_type=compute_type)
    batch_label = "auto" if opts.batch_size == 0 else str(opts.batch_size)
    host.post_event("log", message=f"Device: {device}, compute: {compute_type}, batch_size: {batch_label}")
    return model, device


# The files a CTranslate2 Whisper model is made of. Every fetch and every
# cache lookup names this list, so the copy on disk holds what the next
# lookup goes looking for — asked for a wider set, a download leaves files
# behind that the probe then has to ignore.
CT2_ALLOW_PATTERNS = [
    "config.json", "preprocessor_config.json",
    "model.bin", "tokenizer.json", "vocabulary.*",
]


def probe_model_cache(repo_id: str) -> tuple[Optional[str], Optional[str]]:
    """Find *repo_id* in the local hub cache without reaching the network.

    Three answers, and they are not interchangeable:

    * ``(path, detail)`` — a complete model, ready to load where it lies.
    * ``(None, detail)`` — the folder is there but the weights are not
      finished, so a fetch has to resume. The short ``model.bin`` is
      discarded on the way out: huggingface_hub returns early for a file
      that merely exists, comparing presence and not length, so a retry
      over the top of it would transfer nothing and still report success.
    * ``(None, None)`` — nothing cached. A first install, which has no
      incomplete download to report.

    Every model load asks the cache through here, so the offline lookup and
    the pattern list cannot come to differ between one caller and the next.
    A load that skips it goes online for a model that is already on disk.
    """
    import huggingface_hub

    try:
        local = huggingface_hub.snapshot_download(
            repo_id, local_files_only=True,
            allow_patterns=CT2_ALLOW_PATTERNS,
        )
        ok, detail = _model_bin_status(Path(local))
        if ok:
            return local, detail
        _discard_short_model_bin(Path(local))
    except Exception:
        # Anything the lookup itself cannot answer is answered as "no cache".
        # The caller then fetches, which is the outcome that works whatever
        # went wrong; a lookup that raised must never be the reason a model
        # fails to load.
        return None, None
    return None, detail


def _download_with_progress(host: ProgressHost, repo_id: str) -> str:
    """Download a HuggingFace model with progress events posted to the GUI.

    Returns the local path to use with WhisperModel().
    If the model is already cached and ``model.bin`` looks usable, returns
    immediately with no download events.

    A folder created before ``model.bin`` finished is not treated as a cache
    hit: the download is retried rather than raising, so a half-finished
    fetch completes itself instead of failing the batch.
    """
    import huggingface_hub

    local, detail = probe_model_cache(repo_id)
    if local is not None:
        host.post_event("log", message=f"Model already cached: {repo_id}")
        return local
    if detail is not None:
        host.post_event(
            "log",
            message=(
                f"Cached model is incomplete ({detail}). "
                f"Resuming download…"
            ),
        )

    host.post_event("download_start", repo_id=repo_id)
    host.post_event("log", message=f"Downloading model: {repo_id}")

    local = huggingface_hub.snapshot_download(
        repo_id,
        allow_patterns=CT2_ALLOW_PATTERNS,
        tqdm_class=make_progress_tqdm(
            lambda downloaded, total, desc: host.post_event(
                "download_progress", downloaded=downloaded, total=total,
                file_desc=desc)),
    )
    host.post_event("download_done", repo_id=repo_id)
    host.post_event("log", message=f"Download complete: {repo_id}")
    return local


# ---------------------------------------------------------------------------
# Batched pipeline
# ---------------------------------------------------------------------------

_batched_pipeline_cache: dict = {}


def _get_batched_pipeline(model) -> object:
    """Wrap a WhisperModel in BatchedInferencePipeline for parallel chunk decoding."""
    model_id = id(model)
    if model_id in _batched_pipeline_cache:
        return _batched_pipeline_cache[model_id]
    try:
        from faster_whisper import BatchedInferencePipeline
        pipeline = BatchedInferencePipeline(model=model)
        logger.debug("BatchedInferencePipeline created")
        _batched_pipeline_cache[model_id] = pipeline
        return pipeline
    except (ImportError, AttributeError):
        logger.warning("BatchedInferencePipeline not available; falling back to sequential")
        _batched_pipeline_cache[model_id] = model
        return model


# ---------------------------------------------------------------------------
# Shared transcription helpers
# ---------------------------------------------------------------------------

_PROGRESS_THROTTLE_SEC = 0.10

# How much of the transcript the openai-whisper backend shows in the preview.
# That backend returns everything at once, so this is a tail, not a stream.
_OPENAI_PREVIEW_SEGMENTS = 8


def _emit_progress(host: ProgressHost, file_path: Path, phase: str,
                   percent: float, elapsed: float, eta,
                   speed, processed_seconds: float,
                   total_seconds) -> None:
    """Emit a current_progress event with standard field layout."""
    host.post_event(
        "current_progress",
        path=str(file_path),
        phase=phase,
        percent=percent,
        elapsed=elapsed,
        eta=eta,
        speed=speed,
        processed_seconds=processed_seconds,
        total_seconds=total_seconds,
    )


def _segment_has_content(text: str) -> bool:
    """Whether a segment's text says anything a transcript line could.

    The model occasionally emits a segment holding only punctuation; as a
    transcript paragraph or a subtitle cue it renders as debris, so such a
    segment is dropped before it reaches any output.
    """
    return any(ch.isalnum() for ch in text)


def _normalize_segment(seg, from_dict: bool = False) -> dict:
    """Build a canonical segment dict from openai (dict) or faster-whisper (object).

    When faster-whisper ran with word_timestamps=True the dict also carries
    "words": [{"start", "end", "word"}]. The key is absent otherwise, so
    diarization-off outputs stay byte-identical. The openai path never carries
    words — that backend gets segment-level speaker assignment only.
    """
    if from_dict:
        text = (seg.get("text") or "").strip()
        return {
            "id": seg.get("id"),
            "start": float(seg.get("start", 0.0)),
            "end": float(seg.get("end", 0.0)),
            "text": text,
        }
    text = (seg.text or "").strip()
    normed = {
        "id": getattr(seg, "id", None),
        "start": float(seg.start),
        "end": float(seg.end),
        "text": text,
    }
    words = getattr(seg, "words", None)
    if words:
        normed["words"] = [
            {"start": float(w.start), "end": float(w.end), "word": w.word}
            for w in words
        ]
    return normed


class WindowedRate:
    """Audio seconds per working second, over a trailing window.

    A cumulative rate carries the model's warm-up forever, so late in a
    long file it sits stable and wrong and the countdown built on it
    freezes. The window follows the pace the run is actually making; the
    caller falls back to the cumulative rate until the window has watched
    enough to speak. The time axis is working time, so a pause inside the
    window cannot crater the rate.
    """

    WINDOW_SEC = 45.0
    MIN_SPAN_SEC = 10.0

    def __init__(self):
        self._samples: list = []

    def add(self, worked: float, processed: float) -> None:
        """Record that *processed* audio seconds were done at working
        second *worked*."""
        self._samples.append((worked, processed))
        while self._samples and worked - self._samples[0][0] > self.WINDOW_SEC:
            self._samples.pop(0)

    def rate(self) -> Optional[float]:
        """The window's rate, or None while it has too little to say."""
        if len(self._samples) < 2:
            return None
        first_t, first_p = self._samples[0]
        last_t, last_p = self._samples[-1]
        span = last_t - first_t
        if span < self.MIN_SPAN_SEC or last_p <= first_p:
            return None
        return (last_p - first_p) / span


def _completion_progress(host: ProgressHost, file_path: Path,
                         start_wall: float, total_seconds,
                         processed_end: float,
                         paused_seconds: float = 0.0) -> None:
    """Emit the final 100% progress event after transcription.

    *processed_end* is the end time of the last segment the model emitted,
    content or not — the audio actually worked through, which is what the
    final speed figure divides.

    *paused_seconds* is time the file spent waiting on Pause, which is not
    time it spent transcribing — the same subtraction the GUI's own clock
    makes for the batch.
    """
    elapsed = max(0.0, time.time() - start_wall - paused_seconds)
    speed = (processed_end / elapsed) if elapsed > 0 else None
    final_total = total_seconds or processed_end
    _emit_progress(host, file_path, "transcribing_complete",
                   100, elapsed, 0, speed, final_total, final_total)


# ---------------------------------------------------------------------------
# Transcription backends
# ---------------------------------------------------------------------------

def transcribe_openai(host: ProgressHost, model, file_path: Path, opts: RunOptions, device: str,
                      display_path: Optional[Path] = None,
                      preview=None) -> dict:
    # display_path: the original source file for events/UI. file_path may be a
    # pre-converted temp WAV whose path the GUI doesn't know (rows are keyed by
    # the original path), so events must never carry it.
    # preview: a _SpeakerPreview when speaker turns are known up front. This
    # backend returns the whole transcript at once rather than streaming it,
    # so the labeled preview is rendered after the fact, not live.
    display_path = display_path or file_path
    check_for_cancel(host)
    wait_if_paused(host)

    duration = probe_duration_seconds(file_path)
    start_wall = time.time()
    host.post_event("current_file", name=display_path.name,
                    path=str(display_path), phase="transcribing_openai")
    _emit_progress(host, display_path, "transcribing_openai",
                   0, 0, None, None, 0, duration)

    fp16 = device == "cuda"
    language = None if opts.language == "auto" else opts.language

    result = model.transcribe(
        str(file_path),
        language=language,
        task=opts.task,
        verbose=False,
        fp16=fp16,
        condition_on_previous_text=opts.condition_on_previous_text,
        beam_size=opts.beam_size,
    )

    normed_all = [_normalize_segment(seg, from_dict=True)
                  for seg in result.get("segments", [])]
    segments = [n for n in normed_all if _segment_has_content(n["text"])]

    _completion_progress(host, display_path, start_wall, duration,
                         normed_all[-1]["end"] if normed_all else 0.0)

    if preview is not None:
        # This backend has no live stream, so the transcript goes through the
        # same labeling path in one go. The whole file is primed, so speakers
        # are numbered exactly as the output files number them; only the tail
        # is shown.
        preview.set_language(result.get("language"))
        tail_from = max(0, len(segments) - _OPENAI_PREVIEW_SEGMENTS)
        preview.prime(segments[:tail_from])
        for normed in segments[tail_from:]:
            preview.feed(normed)
    else:
        lines = [s["text"] for s in segments if s["text"]]
        if lines:
            host.post_event(
                "preview",
                text="\n".join(lines[-_OPENAI_PREVIEW_SEGMENTS:]))

    return TranscriptionResult(
        # Joined from the filtered segments, not whisper's own text field,
        # so the .txt output drops the same debris the .srt does.
        text=" ".join(s["text"] for s in segments if s["text"]).strip(),
        segments=segments,
        language=result.get("language"),
        payload_extra={"raw": result},
    )


def _audio_for_engine(path: Path):
    """What faster-whisper is handed for *path*: its samples, or the path.

    A 16 kHz 16-bit PCM WAV, which every file is by the time it arrives here
    when ffmpeg is available, is read into float32 samples, so the engine's
    own decoder is not involved and the Windows package carries none.
    Anything else is handed over as a path for the engine to decode itself,
    which a source install without ffmpeg relies on. The samples take the
    same memory the engine's decoder would use for them.
    """
    try:
        samples, _rate = read_wave_file(path)
    except (OSError, wave.Error, ValueError, EOFError):
        return str(path)
    return samples


def transcribe_faster(host: ProgressHost, model, file_path: Path, opts: RunOptions,
                      display_path: Optional[Path] = None,
                      preview=None,
                      word_timestamps: Optional[bool] = None) -> dict:
    # See transcribe_openai: events carry display_path (the original source
    # file), while file_path may be a pre-converted temp WAV.
    # preview: a _SpeakerPreview when speaker turns are known up front, which
    # renders the live preview with labels; None posts plain preview lines.
    display_path = display_path or file_path
    check_for_cancel(host)
    wait_if_paused(host)

    language = None if opts.language == "auto" else opts.language
    kwargs = {
        "beam_size": opts.beam_size,
        "language": language,
        "task": opts.task,
        "condition_on_previous_text": opts.condition_on_previous_text,
    }
    if opts.vad_filter:
        kwargs["vad_filter"] = True
    # Word-level speaker assignment needs word timestamps (~10-30% CPU cost).
    # Keyed to whether there are speaker turns to assign, not to the option
    # being ticked: a speaker pass that failed leaves nothing to assign, and
    # the file was paying for the timestamps anyway. NOTE: combined with
    # vad_filter, faster-whisper rewrites segment start/end to the first/last
    # word times, so this must stay off when it is not needed.
    if word_timestamps is None:
        word_timestamps = opts.diarize
    if word_timestamps:
        kwargs["word_timestamps"] = True

    effective_batch = opts.batch_size
    if effective_batch == 0:
        effective_batch = _auto_batch_size(opts.device)
    if effective_batch > 1:
        kwargs["batch_size"] = effective_batch

    host.post_event("current_file", name=display_path.name,
                    path=str(display_path), phase="initializing")
    transcriber = _get_batched_pipeline(model) if effective_batch > 1 else model
    segments_iter, info = transcriber.transcribe(_audio_for_engine(file_path),
                                                 **kwargs)

    total_seconds = getattr(info, "duration", None) or probe_duration_seconds(file_path)
    start_wall = time.time()
    last_emit = start_wall
    paused_seconds = 0.0
    window = WindowedRate()
    segments = []
    texts = []

    detected_language = getattr(info, "language", None)
    if preview is not None:
        preview.set_language(detected_language)
    host.post_event("current_file", name=display_path.name,
                    path=str(display_path), phase="transcribing",
                    language=detected_language)

    last_end = 0.0
    for seg in segments_iter:
        check_for_cancel(host)
        paused_seconds += wait_if_paused(host)

        normed = _normalize_segment(seg, from_dict=False)
        last_end = float(seg.end)
        # A contentless segment reaches no output, but it is still audio
        # worked through — it advances the progress figures below.
        if _segment_has_content(normed["text"]):
            texts.append(normed["text"])
            segments.append(normed)

            if preview is not None:
                preview.feed(normed)
            else:
                host.post_event("preview", text=normed["text"])

        now = time.time()
        if now - last_emit >= _PROGRESS_THROTTLE_SEC:
            processed_seconds = float(seg.end)
            percent = (processed_seconds / total_seconds * 100.0) if total_seconds and total_seconds > 0 else 0.0
            elapsed = max(0.0, now - start_wall - paused_seconds)
            window.add(elapsed, processed_seconds)
            # The recent window's pace when it has one; the cumulative
            # rate only until then.
            speed = window.rate() or (
                (processed_seconds / elapsed) if elapsed > 0 else None)
            eta = ((total_seconds - processed_seconds) / speed) if (speed and total_seconds and speed > 0) else None
            _emit_progress(host, display_path, "transcribing",
                           percent, elapsed, eta, speed,
                           processed_seconds, total_seconds)
            last_emit = now

    _completion_progress(host, display_path, start_wall, total_seconds,
                         last_end, paused_seconds)

    return TranscriptionResult(
        text=" ".join([t for t in texts if t]).strip(),
        segments=segments,
        language=getattr(info, "language", None),
        payload_extra={
            "language_probability": getattr(info, "language_probability", None),
            "duration": getattr(info, "duration", None),
            "raw": {
                "language": getattr(info, "language", None),
                "language_probability": getattr(info, "language_probability", None),
                "duration": getattr(info, "duration", None),
                "segments": segments,
            },
        },
    )


# ---------------------------------------------------------------------------
# Speaker diarization (runs before transcription when enabled)
# ---------------------------------------------------------------------------

def _label_language(opts: RunOptions, detected_language) -> Optional[str]:
    """Language whose speaker labels apply to the OUTPUT text.

    task=translate produces English text, which must not carry Hebrew
    "דובר N" labels regardless of what the audio was.
    """
    if opts.task == "translate":
        return "en"
    return detected_language or opts.language


def _diarize_turns(host: ProgressHost, dia_pipeline, audio_path: Path,
                   display_path: Path, opts: RunOptions,
                   file_duration) -> Optional[List[dict]]:
    """Diarize one file and return its speaker turns, before transcription.

    Turns are needed up front so the transcript can be labeled as it streams.

    Failure policy: any per-file diarization error — including MemoryError
    from pyannote's reconstruction memory spike on multi-hour audio — returns
    None, which transcribes the file without speaker labels; the batch
    continues. Cancellation propagates as CancelledByUser.
    """
    from hebrewscribe.core import diarize as dz

    check_for_cancel(host)
    wait_if_paused(host)
    host.post_event("current_file", name=display_path.name,
                    path=str(display_path),
                    phase="identifying_speakers")
    if file_duration and file_duration > dz.LONG_AUDIO_WARN_SECONDS:
        host.post_event(
            "log", level="warning",
            message=f"Warning: {display_path.name} is over 2 hours long — "
                    "speaker identification may use several GB of RAM.")
    waveform = None
    try:
        waveform = dz.load_waveform(audio_path, host)
        annotation = dz.diarize_waveform(
            dia_pipeline, waveform, host, display_path,
            num_speakers=opts.num_speakers, total_seconds=file_duration)
        turns = dz.annotation_to_turns(annotation)
        host.post_event("speakers_detected",
                        count=dz.count_turn_speakers(turns))
        return turns
    except dz.DiarizationCancelled:
        raise CancelledByUser("Cancelled by user.")
    except CancelledByUser:
        raise
    except Exception as exc:
        # Transcript is preserved; only the labels are lost for this file.
        host.post_event(
            "log", level="warning",
            message=f"Warning: speaker identification failed — keeping the "
                    f"transcript without speaker labels ({exc})")
        logger.warning("Diarization failed for %s", display_path,
                       exc_info=True)
        return None
    finally:
        # Free multi-hour tensors before transcription loads its own.
        del waveform


def _apply_speakers(host: ProgressHost, result: TranscriptionResult,
                    turns: List[dict], opts: RunOptions) -> None:
    """Label the finished transcript's segments in place from the turns.

    This is the authoritative assignment — what the output files are written
    from. _SpeakerPreview renders the same turns onto the same segments as
    they stream, for display only; a test pins the two renderings equal.
    """
    from hebrewscribe.core import diarize as dz

    segments = dz.assign_speakers_to_segments(result.segments, turns)
    label_lang = _label_language(opts, result.language)
    speakers = dz.build_speaker_map(segments, label_lang)
    result.segments = segments
    result.speakers = speakers
    host.post_event("log",
                    message=f"Identified {plural(len(speakers), 'speaker')}")


class _SpeakerPreview:
    """Renders the live preview with speaker labels as segments arrive.

    Display only — it never touches the result the output files are written
    from. Segments are fed in transcription order; each is assigned against
    the turns and emitted as one "preview" event per resulting sub-segment
    (a segment spanning a speaker change splits into several).

    The event payload tells the GUI how to place the text:
      speaker_label   display label, or None for unlabeled text
      new_turn        True when this text opens a new speaker paragraph;
                      False means append it to the paragraph on screen
      segment_advance True only on the first sub-segment of a whisper
                      segment, so a split does not inflate the segment count

    Labels are numbered in first-appearance order, exactly as
    build_speaker_map numbers them over the finished segment list — same
    order, same result.
    """

    def __init__(self, host: ProgressHost, turns: List[dict],
                 opts: RunOptions) -> None:
        from hebrewscribe.core import diarize as dz

        self._host = host
        self._turns = turns
        # Turn start times, for the per-segment assignment below. Held once:
        # rebuilding them per segment is O(segments x turns) over a file.
        self._starts = [t["start"] for t in turns]
        self._opts = opts
        self._dz = dz
        self._fmt = dz.speaker_label_format(_label_language(opts, None))
        self._labels: dict = {}
        self._current_speaker = object()  # sentinel: matches no real speaker

    def set_language(self, detected_language) -> None:
        """Fix the label language once the backend has detected it.

        Must be called before the first feed(): with language="auto" the
        format is unknowable at construction, and _apply_speakers resolves it
        the same way for the output files.
        """
        self._fmt = self._dz.speaker_label_format(
            _label_language(self._opts, detected_language))

    def _label_for(self, speaker) -> Optional[str]:
        if speaker is None:
            return None
        if speaker not in self._labels:
            self._labels[speaker] = self._fmt.format(n=len(self._labels) + 1)
        return self._labels[speaker]

    def prime(self, segments: List[dict]) -> None:
        """Number the speakers in *segments* without showing anything.

        A backend that shows only the tail of a transcript primes the rest, so
        the labels on screen are the ones the output files use rather than a
        numbering that restarts partway through.

        Priming takes the numbering and leaves the turn cursor where it began,
        so the first segment actually shown opens a labelled turn even when the
        same speaker was already talking before it.
        """
        for segment in segments:
            self._absorb(segment)
        self._current_speaker = object()

    def feed(self, segment: dict) -> None:
        """Assign one segment and post its text to the live preview."""
        for order, (text, label, new_turn) in enumerate(
                self._absorb(segment)):
            self._host.post_event("preview", text=text, speaker_label=label,
                                  new_turn=new_turn,
                                  segment_advance=(order == 0))

    def _absorb(self, segment: dict) -> List[tuple]:
        """Assign one segment, returning its (text, label, new_turn) pieces.

        A segment spanning a speaker change yields several.
        """
        assigned = self._dz.assign_speakers_to_segments(
            [segment], self._turns, starts=self._starts)
        pieces = []
        for sub in assigned:
            speaker = sub.get("speaker")
            # Numbering follows build_speaker_map, which counts a speaker's
            # first appearance on any segment, including an empty one.
            label = self._label_for(speaker)
            text = (sub.get("text") or "").strip()
            if not text:
                # Grouping follows format_speaker_transcript, which drops empty
                # segments — one must not split a speaker's turn in two.
                continue
            new_turn = speaker != self._current_speaker
            self._current_speaker = speaker
            pieces.append((text, label, new_turn))
        return pieces


# ---------------------------------------------------------------------------
# Output writing
# ---------------------------------------------------------------------------

def write_outputs(host: ProgressHost, source_file: Path, opts: RunOptions,
                  result: TranscriptionResult, used_stems: set) -> List[str]:
    """Write one file's transcripts and return the paths written.

    The collision rule can pick a stem other than the source file's, so the
    names are only known here — a consumer that wants to reveal them is told
    rather than left to rebuild them.
    """
    out_dir = Path(opts.output_dir)
    stem = unique_stem(source_file, out_dir, opts.formats, used_stems,
                       overwrite=opts.overwrite_outputs)

    # Both of these change what the user finds on disk, so both are said
    # out loud: the terminal prints a log line only at warning level, and a
    # file quietly written under another name is the thing worth knowing.
    if stem != safe_stem(source_file):
        host.post_event("log", level="warning",
                        message=f"Output renamed to '{stem}.*' to avoid collision")
    elif opts.overwrite_outputs and any(
            (out_dir / f"{stem}.{fmt}").exists() for fmt in opts.formats):
        host.post_event("log", level="warning",
                        message=f"Replacing the existing '{stem}.*'")

    written: List[str] = []
    if "txt" in opts.formats:
        path = out_dir / f"{stem}.txt"
        write_txt(path, result.text,
                  segments=result.segments, speakers=result.speakers)
        written.append(str(path))
    if "srt" in opts.formats:
        path = out_dir / f"{stem}.srt"
        write_srt(path, result.segments, speakers=result.speakers)
        written.append(str(path))
    if "json" in opts.formats:
        path = out_dir / f"{stem}.json"
        write_json(path, str(source_file),
                   opts.backend, opts.model_spec, result.to_payload())
        written.append(str(path))
    return written


def _process_one_file(host: ProgressHost, model, opts: RunOptions,
                      resolved_device: str, source_file: Path, file_duration,
                      dia_pipeline, used_stems: set,
                      file_state: dict) -> TranscriptionResult:
    """Take one queued file from validation through to written outputs.

    The single owner of the per-file stage order, so the main loop and the
    model-recovery retry cannot drift apart. Speaker identification runs
    before transcription: its turns are what let the live preview label text
    as it arrives, instead of relabelling it afterwards.

    file_state carries per-file work across a model-recovery retry of the same
    file. Diarization depends only on the audio, so its turns survive a failed
    transcription attempt and are computed once per file, not once per attempt.

    Returns the transcription result; batch counters and row events stay with
    the caller.
    """
    validate_audio_file(source_file)

    audio_path = preconvert_audio(source_file)
    if audio_path != source_file:
        host.post_event("log",
                        message=f"Pre-converted to WAV: {audio_path.name}")

    if dia_pipeline is not None and "turns" not in file_state:
        file_state["turns"] = _diarize_turns(
            host, dia_pipeline, audio_path, source_file, opts, file_duration)
    turns = file_state.get("turns")

    preview = _SpeakerPreview(host, turns, opts) if turns else None

    result = engines.engine_named(opts.backend).transcribe(
        host, model, audio_path, opts, resolved_device,
        display_path=source_file, preview=preview,
        word_timestamps=bool(turns))

    # An empty turn list is a successful pass that found no speech, and still
    # reports; None means the pass failed and has already warned.
    if turns is not None:
        _apply_speakers(host, result, turns, opts)

    check_for_cancel(host)
    wait_if_paused(host)
    host.post_event("current_file", name=source_file.name,
                    path=str(source_file), phase="writing_outputs",
                    language=result.language)
    file_state["outputs"] = write_outputs(host, source_file, opts, result,
                                          used_stems)
    return result


# ---------------------------------------------------------------------------
# Main worker loop
# ---------------------------------------------------------------------------

def run_transcription_worker(host: QueueHost, opts: RunOptions) -> None:
    """Run the transcription batch. Called from a background thread.

    The worker pulls files one at a time via host.next_file() instead of
    iterating a frozen snapshot, so the GUI can reorder — and lengthen or
    shorten — the queue while the run is going. It therefore never states
    "n of N": both figures belong to the queue at the moment they are read,
    and whoever renders them reads them there.
    """

    done_count = 0
    failed_count = 0
    used_stems: set = set()

    try:
        _validate_opts(opts)
        engine = engines.engine_named(opts.backend)
        host.post_event("job_status", code="loading_model")
        try:
            model, resolved_device = load_model(host, opts)
        except Exception as load_exc:
            # Auto-recover from a corrupt or format-incompatible model cache.
            # This fires when model.bin is missing, truncated, or was written by
            # a different ctranslate2 major version (e.g. after rebuilding the
            # installer against a newer Python/ctranslate2).
            if _is_ct2_corruption_error(load_exc) and engine.keeps_hub_cache:
                host.post_event("log",
                                message="Model failed to load (cache corrupt or "
                                        "incompatible format). Attempting recovery…")
                model, resolved_device = _purge_and_reload(host, opts)
            else:
                raise
        host.post_event("log", message=f"Model loaded on device: {resolved_device}")

        # --- Optional diarization pipeline (loaded once per batch) ---
        # Any load failure degrades the whole batch to no-diarization; it
        # never kills the run. Cancel during the first-use weights download
        # propagates as a normal cancellation.
        dia_pipeline = None
        if opts.diarize:
            host.post_event("job_status", code="loading_speaker_model")
            try:
                from hebrewscribe.core import diarize as _dz
            except Exception:
                _dz = None
                logger.warning("hebrewscribe.core.diarize failed to import",
                               exc_info=True)
            if _dz is not None:
                try:
                    dia_pipeline = _dz.load_diarization_pipeline(
                        host, opts.diarize_device)
                except CancelledByUser:
                    raise
                except _dz.DiarizationCancelled:
                    raise CancelledByUser("Cancelled by user.")
                except Exception as dia_exc:
                    host.post_event(
                        "log", level="warning",
                        message="Warning: speaker identification unavailable — "
                                f"continuing without speaker labels ({dia_exc})")
                    logger.warning("Diarization pipeline load failed",
                                   exc_info=True)
                    dia_pipeline = None
            else:
                host.post_event(
                    "log", level="warning",
                    message="Warning: speaker identification unavailable — "
                            "continuing without speaker labels.")
        host.post_event("job_status", code="model_ready")

        model_recovered = False  # True after one successful purge+reload

        while True:
            check_for_cancel(host)
            wait_if_paused(host)
            if host.stop_requested:
                break

            file_path = host.next_file()
            if file_path is None:
                break

            p = Path(file_path)
            file_duration = probe_duration_seconds(p)
            host.post_event("file_started", path=file_path, name=p.name,
                            phase="preparing", duration=file_duration)
            host.post_event("overall_progress", value=done_count)
            host.post_event("job_status", code="file", name=p.name)
            host.post_event("log", message=f"Transcribing: {p.name}")

            file_state: dict = {}  # survives a model-recovery retry of this file
            try:
                result = _process_one_file(host, model, opts, resolved_device,
                                           p, file_duration, dia_pipeline,
                                           used_stems, file_state)
                done_count += 1
                host.post_event("file_finished", path=file_path,
                                language=result.language,
                                audio_seconds=file_duration,
                                outputs=file_state.get("outputs", []))
                host.post_event("overall_progress", value=done_count)
                host.post_event("log", message=f"Done: {p.name}")
            except CancelledByUser:
                host.post_event("file_failed", path=file_path, status=CANCELLED)
                raise
            except Exception as file_exc:
                # --- Auto-recovery for corrupt CTranslate2 models ---
                if (
                    _is_ct2_corruption_error(file_exc)
                    and not model_recovered
                    and engine.keeps_hub_cache
                ):
                    host.post_event("log",
                                    message=f"Detected model corruption in {p.name}, "
                                            f"attempting automatic recovery…")
                    try:
                        model, resolved_device = _purge_and_reload(host, opts)
                        model_recovered = True

                        # Retry the same file with the fresh model.
                        host.post_event("log", message=f"Retrying: {p.name}")
                        host.post_event("job_status", code="file",
                                        name=p.name, retry=True)
                        host.post_event("file_started", path=file_path,
                                        name=p.name, phase="retrying",
                                        duration=file_duration)

                        result = _process_one_file(
                            host, model, opts, resolved_device, p,
                            file_duration, dia_pipeline, used_stems,
                            file_state)
                        done_count += 1
                        host.post_event("file_finished", path=file_path,
                                        language=result.language,
                                        audio_seconds=file_duration,
                                        outputs=file_state.get("outputs", []))
                        host.post_event("overall_progress", value=done_count)
                        host.post_event("log", message=f"Done (after recovery): {p.name}")
                        continue  # skip the failure path below
                    except CancelledByUser:
                        host.post_event("file_failed", path=file_path,
                                        status=CANCELLED)
                        raise
                    except Exception as retry_exc:
                        # Recovery or retry failed — fall through to normal
                        # failure handling with the *retry* exception.
                        file_exc = retry_exc
                        host.post_event("log",
                                        message=f"Recovery failed for {p.name}: "
                                                f"{retry_exc}")

                failed_count += 1
                # What the window puts in front of the user, as it stands.
                # The stack goes to the log two lines below, where someone
                # diagnosing the failure can find it.
                host.post_event("file_failed", path=file_path, status=FAILED,
                                error_message=str(file_exc))
                host.post_event("overall_progress", value=done_count)
                host.post_event("log", message=f"ERROR in {p.name}: {file_exc}")
                host.post_event("log", message=traceback.format_exc())
            finally:
                # After the recovery retry, so the retry can still reuse it.
                discard_preconverted(p)

        if host.cancel_requested:
            host.post_event("done", cancelled=True, stopped=False, done_count=done_count, failed_count=failed_count)
        elif host.stop_requested:
            host.post_event("done", cancelled=False, stopped=True, done_count=done_count, failed_count=failed_count)
        else:
            host.post_event("done", cancelled=False, stopped=False, done_count=done_count, failed_count=failed_count)
    except CancelledByUser:
        host.post_event("done", cancelled=True, stopped=False, done_count=done_count, failed_count=failed_count)
    except Exception as e:
        host.post_event("failed", message=f"{e}\n\n{traceback.format_exc()}")


# ---------------------------------------------------------------------------
# Self-test: validate the full pipeline with a tiny model and short clip
# ---------------------------------------------------------------------------

# Number of checks run_selftest performs — keep in sync with its docstring
# list; the GUI's "Running N checks…" label reads this.
SELFTEST_CHECK_COUNT = 7


@dataclass
class SelfTestCheck:
    """One self-test step's outcome.

    ``code`` names the outcome and ``params`` carries its figures; the
    frontend words them.
    """
    status: str              # "ok" | "warn" | "fail" | "skip"
    code: str
    params: Dict[str, object] = field(default_factory=dict)


@dataclass
class SelfTestResult:
    """Result of run_selftest()."""
    passed: bool
    checks: List["SelfTestCheck"]
    error: Optional[str]     # traceback if a fatal error occurred
    elapsed: float           # total wall-clock seconds


def run_selftest(host: ProgressHost, backend: str, device: str,
                 compute_type: str,
                 output_dir: Optional[str] = None) -> SelfTestResult:
    """Run a quick self-test using the user's current engine settings.

    *output_dir* is the folder the transcripts would go to. The writing check
    uses a scratch directory inside it, so the answer is about the place the
    user's files will actually land; with no folder chosen it falls back to a
    scratch directory of its own.

    Tests:
      1. Test audio fixture is available
      2. ffmpeg is reachable
      3. Backend package imports
      4. Model loads on the selected device/compute_type
      5. Transcription produces non-empty output
      6. Output files can be written
      7. Speaker identification loads (optional — skipped when not installed)

    Loads the engine's own small model — the one its record names, about
    75 MB — regardless of the user's model selection, to keep the test fast
    (~2-5 seconds on CPU).
    """
    checks: List[SelfTestCheck] = []
    start = time.time()

    try:
        # --- 1. Fixture ---
        audio = _selftest_audio_path()
        if audio is None or not audio.exists():
            checks.append(SelfTestCheck("fail", "audio_missing"))
            return SelfTestResult(False, checks, None, time.time() - start)
        checks.append(SelfTestCheck("ok", "audio_found", {"name": audio.name}))

        # --- 2. ffmpeg ---
        if ffmpeg_available():
            checks.append(SelfTestCheck("ok", "ffmpeg_ok"))
        else:
            checks.append(SelfTestCheck("warn", "ffmpeg_missing"))

        # --- 3. Engine import ---
        # The strict check. Listing an engine only locates its package; this
        # is where it is imported, so an engine that is present but cannot
        # load is reported here. The package name comes off the engine's own
        # record, never off the name the settings hold.
        engine = engines.engine_named(backend)
        try:
            importlib.import_module(engine.package)
            checks.append(SelfTestCheck("ok", "backend_ok", {"backend": engine.name}))
        except ImportError:
            checks.append(SelfTestCheck("fail", "backend_missing", {"backend": engine.name}))
            return SelfTestResult(False, checks, None, time.time() - start)

        # --- 4. Model load ---
        host.post_event("selftest_progress", step="loading_model")
        test_opts = RunOptions(
            backend=backend,
            model_spec=engine.selftest_model,
            output_dir="",  # placeholder, overridden below
            language="en",
            task="transcribe",
            device=device,
            compute_type=compute_type,
            beam_size=1,
            vad_filter=False,
            condition_on_previous_text=False,
            batch_size=0,
            formats=["txt"],
        )
        model, resolved_device = load_model(host, test_opts)
        checks.append(SelfTestCheck("ok", "model_loaded", {"device": resolved_device}))

        # --- 5. Transcription ---
        host.post_event("selftest_progress", step="transcribing")
        result = engine.transcribe(host, model, audio, test_opts,
                                   resolved_device)

        text = (result.text or "").strip()
        seg_count = len(result.segments)
        if text and seg_count > 0:
            checks.append(SelfTestCheck(
                "ok", "transcribed", {"count": seg_count}))
        elif text:
            checks.append(SelfTestCheck("ok", "transcribed_no_segments"))
        else:
            checks.append(SelfTestCheck("fail", "transcribed_nothing"))
            return SelfTestResult(False, checks, None, time.time() - start)

        # --- 6. Output writing ---
        host.post_event("selftest_progress", step="writing_outputs")
        try:
            # ignore_cleanup_errors: a sync client or antivirus watching the
            # output folder can hold a scratch file open at cleanup time,
            # and a cleanup failure is not a writability failure.
            scratch = tempfile.TemporaryDirectory(dir=output_dir or None,
                                                  ignore_cleanup_errors=True)
        except OSError as exc:
            # The folder the transcripts would go to cannot be written, which
            # is the answer the user came for — name it, rather than passing
            # by writing somewhere else.
            checks.append(SelfTestCheck(
                "fail", "output_folder_unwritable",
                {"folder": output_dir, "error": exc.strerror or str(exc)}))
            return SelfTestResult(False, checks, None, time.time() - start)
        with scratch as tmpdir:
            test_opts_out = RunOptions(
                backend=test_opts.backend,
                model_spec=test_opts.model_spec,
                output_dir=tmpdir,
                language="en", task="transcribe",
                device=device, compute_type=compute_type,
                beam_size=1, vad_filter=False,
                condition_on_previous_text=False,
                batch_size=0, formats=["txt", "srt", "json"],
            )
            used: set = set()
            write_outputs(host, audio, test_opts_out, result, used)
            written = list(Path(tmpdir).glob("*"))
            if len(written) >= 3:
                checks.append(SelfTestCheck(
                    "ok", "outputs_written", {"count": len(written)}))
            else:
                checks.append(SelfTestCheck(
                    "fail", "outputs_incomplete",
                    {"expected": 3, "count": len(written)}))
                return SelfTestResult(False, checks, None, time.time() - start)

        # --- 7. Speaker identification (optional) ---
        try:
            from hebrewscribe.core.diarize import (is_diarization_available,
                                              load_diarization_pipeline,
                                              resolve_weights_dir)
            if not is_diarization_available():
                checks.append(SelfTestCheck("skip", "speakers_not_installed"))
            elif resolve_weights_dir() is None:
                checks.append(SelfTestCheck("warn", "speakers_download_pending"))
            else:
                host.post_event("selftest_progress",
                                step="loading_speaker_model")
                try:
                    load_diarization_pipeline(host, "cpu")
                    checks.append(SelfTestCheck("ok", "speakers_ok"))
                except Exception as dia_exc:
                    checks.append(SelfTestCheck(
                        "fail", "speakers_broken", {"error": str(dia_exc)}))
                    return SelfTestResult(False, checks, None,
                                          time.time() - start)
        except CancelledByUser:
            raise
        except Exception as dia_exc:
            checks.append(SelfTestCheck(
                "warn", "speakers_check_skipped", {"error": str(dia_exc)}))

        elapsed = time.time() - start
        return SelfTestResult(True, checks, None, elapsed)

    except CancelledByUser:
        checks.append(SelfTestCheck("skip", "cancelled"))
        return SelfTestResult(False, checks, None, time.time() - start)
    except Exception as e:
        checks.append(SelfTestCheck("fail", "error", {"error": str(e)}))
        return SelfTestResult(False, checks, traceback.format_exc(),
                              time.time() - start)
