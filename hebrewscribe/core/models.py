"""Model detection: find locally cached Whisper models for both backends."""

import logging
import os
import stat
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger("HebrewScribe")

OPENAI_MODELS = [
    "tiny.en", "tiny",
    "base.en", "base",
    "small.en", "small",
    "medium.en", "medium",
    "large", "turbo",
]

# What openai-whisper loads when no model is named. Its models are named
# directly rather than recommended per language, so the default is the
# curated list's fast multilingual model.
OPENAI_DEFAULT_MODEL = "turbo"

# Curated repo IDs offered for download.
# Order: Hebrew-specific, English-specific, multilingual.
FASTER_WHISPER_MODELS = [
    "ivrit-ai/whisper-large-v3-turbo-ct2",
    "Systran/faster-distil-whisper-large-v3",
    "Systran/faster-whisper-large-v3",
]

# Models HebrewScribe no longer uses, mapped to the model that replaced them.
# They stay in KNOWN_MODELS below so a copy already on disk keeps its name and
# size in the UI, and they are never offered for download or auto-selected.
SUPERSEDED_MODELS: Dict[str, str] = {
    "ivrit-ai/whisper-large-v3-ct2": "ivrit-ai/whisper-large-v3-turbo-ct2",
    "ivrit-ai/whisper-large-v2-ct2": "ivrit-ai/whisper-large-v3-turbo-ct2",
}

# Bumped whenever the model policy moves. Version 1 discarded the cached
# per-language display labels the recommendation change had made stale;
# version 2 converts what remains to model specs — repository ids and paths —
# which stay valid however the display later renames things.
MODEL_POLICY_VERSION = 2

# ---------------------------------------------------------------------------
# Language affinity: which language each known model is best for.
# "he" = Hebrew, "en" = English, None = multilingual / unknown.
# Keys match against: repo slug (ivrit-ai/whisper-large-v3-turbo-ct2), directory
# name (whisper-large-v3-turbo-ct2), or openai model name (tiny.en).
# ---------------------------------------------------------------------------

# Friendly names must not contain one another: the model list matches them
# as substrings of a rendered label when it deduplicates entries and re-picks
# a selection, so an overlapping pair would make the result depend on
# iteration order. A test pins this.
KNOWN_MODELS: Dict[str, dict] = {
    # --- Hebrew ---
    "ivrit-ai/whisper-large-v3-turbo-ct2": {
        "friendly": "ivrit-ai turbo v3",
        "lang": "he",
    },
    "ivrit-ai/whisper-large-v3-ct2": {
        "friendly": "ivrit-ai large-v3",
        "lang": "he",
    },
    "ivrit-ai/whisper-large-v2-ct2": {
        "friendly": "ivrit-ai large-v2",
        "lang": "he",
    },
    # directory-name variants that appear as [local]
    "whisper-large-v3-turbo-ct2": {
        "friendly": "ivrit-ai turbo v3",
        "lang": "he",
    },
    "whisper-large-v3-ct2": {
        "friendly": "ivrit-ai large-v3",
        "lang": "he",
    },
    "whisper-large-v2-ct2": {
        "friendly": "ivrit-ai large-v2",
        "lang": "he",
    },
    # --- English (distil = English-only by design) ---
    "Systran/faster-distil-whisper-large-v3": {
        "friendly": "distil-large-v3",
        "lang": "en",
    },
    "faster-distil-whisper-large-v3": {
        "friendly": "distil-large-v3",
        "lang": "en",
    },
    "Systran/faster-whisper-large-v3": {
        "friendly": "whisper large-v3",
        "lang": None,
    },
    "faster-whisper-large-v3": {
        "friendly": "whisper large-v3",
        "lang": None,
    },
    "Systran/faster-distil-whisper-large-v2": {
        "friendly": "distil-large-v2",
        "lang": "en",
    },
    "Systran/faster-distil-whisper-medium.en": {
        "friendly": "distil-medium.en",
        "lang": "en",
    },
}

# Recommended model per language (used for auto-selection).
# Values are the specs the engine loads.
RECOMMENDED_MODEL: Dict[str, str] = {
    "he": "ivrit-ai/whisper-large-v3-turbo-ct2",
    "en": "Systran/faster-distil-whisper-large-v3",
    "ru": "Systran/faster-whisper-large-v3",
    "fr": "Systran/faster-whisper-large-v3",
    "pl": "Systran/faster-whisper-large-v3",
    "zh": "Systran/faster-whisper-large-v3",
}

# Download size of each model, decimal GB, for display. Key = friendly name or
# raw name. Decimal is also what format_gb() below reports, so a table entry and
# a measured folder never disagree.
MODEL_SIZES: Dict[str, str] = {
    "ivrit-ai turbo v3": "1.6 GB",
    "ivrit-ai large-v3": "3.1 GB",
    "ivrit-ai large-v2": "3.1 GB",
    "distil-large-v3": "1.5 GB",
    "distil-large-v2": "1.5 GB",
    "distil-medium.en": "0.8 GB",
    "whisper large-v3": "3.1 GB",
    # openai-whisper models
    "tiny.en": "0.07 GB",
    "tiny": "0.07 GB",
    "base.en": "0.14 GB",
    "base": "0.14 GB",
    "small.en": "0.46 GB",
    "small": "0.46 GB",
    "medium.en": "1.4 GB",
    "medium": "1.4 GB",
    "large": "3.1 GB",
    "turbo": "1.6 GB",
}


def _infer_lang(name: str) -> Optional[str]:
    """Infer language affinity from a model name string using heuristics."""
    low = name.lower()
    if "ivrit" in low:
        return "he"
    if low.endswith(".en") or "distil" in low:
        return "en"
    return None


def model_lang(model_spec: str) -> Optional[str]:
    """The language affinity of *model_spec*: 'he', 'en', or None.

    Reads the known-model table first, then falls back to heuristics over
    the whole name — an uncurated repository can carry its language in
    its org segment, which is as much its identity as the basename.
    """
    info = KNOWN_MODELS.get(model_spec)
    if info is not None:
        return info.get("lang")
    return _infer_lang(model_spec)


def superseded_by(model_spec: str) -> List[str]:
    """Return the repo IDs that *model_spec* replaced.

    Used to offer the disk space back: an install that has been through an
    earlier version may still hold a model nothing will load again.
    """
    return [old for old, new in SUPERSEDED_MODELS.items() if new == model_spec]


def faster_whisper_repo(model_spec: str) -> str:
    """Return the repository faster-whisper loads *model_spec* from.

    faster-whisper accepts short size names - ``large``, ``turbo`` - as well as
    repository ids, and turns a short name into a repository of its own
    choosing. Dictation always transcribes with faster-whisper, whichever
    engine the model list on screen was built for, so a short name has to be
    resolved before anything can say what will be fetched or whether it is
    already here. Anything already naming a repository or a folder, and any
    name faster-whisper does not recognise, is returned unchanged.
    """
    if "/" in model_spec or os.sep in model_spec:
        return model_spec
    try:
        from faster_whisper.utils import _MODELS
    except Exception:
        logger.debug("faster-whisper model table unavailable", exc_info=True)
        return model_spec
    return _MODELS.get(model_spec, model_spec)


def is_hub_repo_id(model_spec: str) -> bool:
    """Whether *model_spec* names a Hugging Face repository rather than a folder.

    A repository id is ``org/name``: one slash, not an absolute path, and
    nothing on disk by that name — so a cached copy's own path, or a folder
    the user keeps, is never handed to the download client. Which engines
    fetch such a name from the hub, and what they fetch, is theirs to
    decide; this is only the shape of the name.
    """
    return (
        "/" in model_spec
        and not Path(model_spec).is_absolute()
        and model_spec.count("/") == 1
        and not Path(model_spec).exists()
    )


def get_cache_dirs() -> List[Path]:
    """Return the model cache roots this application manages.

    These are also the only roots anything is removed from: a cached model is
    eligible for deletion only when it sits directly inside one of them. Model
    detection additionally searches any roots the user has configured, which
    are offered for use but never deleted. Detection is deliberately the
    broader of the two, because offering an unusable model costs a failed load
    while deleting the wrong directory costs data.
    """
    candidates = []

    env_whisper = os.environ.get("WHISPER_CACHE_DIR")
    if env_whisper:
        candidates.append(Path(env_whisper))

    candidates.append(Path.home() / ".cache" / "whisper")

    # Ordered as huggingface_hub resolves them: HF_HUB_CACHE names the hub
    # directory outright and wins over HF_HOME, so it comes first.
    hub_cache = os.environ.get("HF_HUB_CACHE")
    if hub_cache:
        candidates.append(Path(hub_cache))

    # The older name for the same setting, still honoured upstream.
    legacy_hub_cache = os.environ.get("HUGGINGFACE_HUB_CACHE")
    if legacy_hub_cache:
        candidates.append(Path(legacy_hub_cache))

    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        candidates.append(Path(hf_home) / "hub")
        candidates.append(Path(hf_home))

    # With none of the HF_* names set, huggingface_hub derives HF_HOME from
    # XDG_CACHE_HOME and only falls back to ~/.cache when it is unset. Without
    # this entry the app cannot find — or repair — a cache it downloaded
    # itself on a machine that sets it.
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache:
        candidates.append(Path(xdg_cache) / "huggingface" / "hub")

    candidates.append(Path.home() / ".cache" / "huggingface" / "hub")

    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        candidates.append(Path(local_app_data) / "huggingface" / "hub")

    app_data = os.environ.get("APPDATA")
    if app_data:
        candidates.append(Path(app_data) / "huggingface" / "hub")

    out = []
    seen = set()
    for p in candidates:
        key = str(p).lower()
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def get_primary_model_cache_dir() -> Optional[Path]:
    """Return the first existing model cache directory, or None."""
    for p in get_cache_dirs():
        if p.exists():
            return p
    return None


def detect_openai_cached_models() -> List[str]:
    found = set()
    possible_roots = []

    env_whisper = os.environ.get("WHISPER_CACHE_DIR")
    if env_whisper:
        possible_roots.append(Path(env_whisper))
    possible_roots.append(Path.home() / ".cache" / "whisper")

    for root in possible_roots:
        if not root.exists():
            continue
        for model in OPENAI_MODELS:
            if (root / f"{model}.pt").exists():
                found.add(model)
        for pt in root.glob("*.pt"):
            found.add(pt.stem)

    return sorted(found, key=lambda x: OPENAI_MODELS.index(x) if x in OPENAI_MODELS else 999)


# The smallest weight file that can be a usable CT2 Whisper model — the
# tiny model is about 75 MB. A file below this is an interrupted download or
# a placeholder, never a model, and offering it as one sends the user into a
# load that fails with nothing to explain it.
MIN_MODEL_BIN_BYTES = 10 * 1024 * 1024


def _looks_like_ct2_model_dir(path: Path) -> bool:
    """Whether *path* holds a model that could actually be loaded."""
    if not path.is_dir():
        return False
    model_bin = path / "model.bin"
    try:
        if model_bin.stat().st_size < MIN_MODEL_BIN_BYTES:
            return False
    except OSError:
        return False  # missing, or unreadable, which comes to the same thing
    return ((path / "config.json").exists()
            or (path / "tokenizer.json").exists())


def dir_size_bytes(path: Path) -> Optional[int]:
    """Return the total size of the files under *path*, or None on error.

    Each underlying file counts once. A HuggingFace cache reaches the same bytes
    by two names — ``blobs/<etag>`` and the ``snapshots/<rev>`` entry pointing at
    it — so counting directory entries would double the figure for a whole
    repository directory, while ignoring links would report nothing for a
    snapshot directory on its own. Device and inode tell the two names apart.
    """
    seen = set()
    total = 0
    try:
        entries = path.rglob("*")
        for entry in entries:
            try:
                info = entry.stat()
            except OSError:
                continue  # broken link, or vanished mid-walk
            if not stat.S_ISREG(info.st_mode):
                continue
            # A stat that could not open the file reports inode 0 (Windows,
            # where another program may hold model.bin). Zero identifies no
            # file, so those entries are counted rather than deduplicated —
            # counting one twice beats collapsing every locked file into one.
            if info.st_ino:
                key = (info.st_dev, info.st_ino)
                if key in seen:
                    continue
                seen.add(key)
            total += info.st_size
    except OSError:
        logger.debug("Could not measure %s", path, exc_info=True)
        return None
    return total


def format_gb(num_bytes: int) -> str:
    """Format *num_bytes* as 'X.X GB', decimal, matching MODEL_SIZES."""
    return f"{num_bytes / 1_000_000_000:.1f} GB"


def dir_size_gb(path: Path) -> Optional[str]:
    """Return total size of files in *path* formatted as 'X.X GB', or None."""
    total = dir_size_bytes(path)
    if total is None or total < 10_000_000:
        return None
    return format_gb(total)


def detect_faster_whisper_local_models(extra_roots: List[str]) -> List[Tuple[str, str]]:
    """Find locally cached CT2 models as ``(name, resolved_path)`` pairs.

    The name is the model's identity \u2014 a repository id for a hub-cached
    copy, otherwise the directory's own name. What a person sees it
    called is composed from that identity on the display side.

    Pairs come back in scan order. A consumer sorts by the names it
    composes, and a stable sort then keeps first-scanned precedence for
    two copies whose composed names collide.
    """
    results: List[Tuple[str, str]] = []
    seen_paths = set()

    def _add(raw_name: str, resolved_path: str) -> None:
        if resolved_path not in seen_paths:
            seen_paths.add(resolved_path)
            results.append((raw_name, resolved_path))

    roots = get_cache_dirs() + [Path(x) for x in extra_roots if x]
    for root in roots:
        if not root.exists():
            continue

        if _looks_like_ct2_model_dir(root):
            _add(root.name, str(root.resolve()))

        try:
            for child in root.iterdir():
                if _looks_like_ct2_model_dir(child):
                    _add(child.name, str(child.resolve()))
        except Exception:
            logger.debug("Error scanning model dir %s", root, exc_info=True)

        try:
            for model_dir in root.glob("models--*"):
                snapshots = model_dir / "snapshots"
                if not snapshots.exists():
                    continue
                for snap in snapshots.iterdir():
                    if _looks_like_ct2_model_dir(snap):
                        repo_name = model_dir.name.replace("models--", "").replace("--", "/")
                        _add(repo_name, str(snap.resolve()))
        except Exception:
            logger.debug("Error scanning HuggingFace model cache in %s", root, exc_info=True)

        for depth1 in list(root.glob("*"))[:200]:
            if depth1.is_dir() and _looks_like_ct2_model_dir(depth1):
                _add(depth1.name, str(depth1.resolve()))
            if depth1.is_dir():
                try:
                    for depth2 in list(depth1.glob("*"))[:100]:
                        if depth2.is_dir() and _looks_like_ct2_model_dir(depth2):
                            _add(depth2.name, str(depth2.resolve()))
                except Exception:
                    logger.debug("Error scanning subdirectory %s", depth1, exc_info=True)

    return results
