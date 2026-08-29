"""Model labels: how a model is named on screen.

The engine identifies a model by its spec — a repository id, a directory
name, or a path — and holds its metadata: display name, language
affinity, download size. The label a person sees in the model list is
composed here from that metadata: the recommended-model star, the source
tag, the language, the size. Labels exist only on screen; the config and
the engine store specs.
"""

import re
from pathlib import Path
from typing import Optional, Tuple

from hebrewscribe.core.models import (
    KNOWN_MODELS, MODEL_SIZES, RECOMMENDED_MODEL, dir_size_gb, model_lang,
)
from hebrewscribe.ui.format import LANGUAGE_DISPLAY

# The display names that carry the recommendation star: every model some
# language's recommendation resolves to.
_RECOMMENDED_NAMES = frozenset(
    KNOWN_MODELS[spec]["friendly"]
    for spec in RECOMMENDED_MODEL.values() if spec in KNOWN_MODELS
)


def recommended_display_name(lang: str) -> str:
    """The display name the recommendation for *lang* resolves to, or ""."""
    spec = RECOMMENDED_MODEL.get(lang, "")
    return KNOWN_MODELS.get(spec, {}).get("friendly", "")


def _lang_tag(lang: Optional[str]) -> str:
    """Return a language tag for display."""
    return LANGUAGE_DISPLAY.get(lang, "Multilingual") if lang else "Multilingual"


def _size_suffix(friendly_name: str) -> str:
    """Return ' · 3.1 GB' if size is known, else empty string."""
    size = MODEL_SIZES.get(friendly_name, "")
    return f" · {size}" if size else ""


def friendly_label(raw_name: str, source_tag: str = "local",
                   path: Optional[str] = None) -> str:
    """Build a human-readable label for *raw_name* (repo slug or dir name).

    Returns e.g. ``"★ ivrit-ai turbo v3 [local] — Hebrew · 1.6 GB"``.
    Given a *path*, a model whose size the table does not know is measured
    on disk instead, so a detected model still shows what it occupies.
    """
    info = KNOWN_MODELS.get(raw_name)
    if info:
        fname = info["friendly"]
        prefix = "★ " if fname in _RECOMMENDED_NAMES else ""
        size = _size_suffix(fname)
        label = f"{prefix}{fname} [{source_tag}] — {_lang_tag(info['lang'])}{size}"
    else:
        size = _size_suffix(raw_name)
        label = f"{raw_name} [{source_tag}] — {_lang_tag(model_lang(raw_name))}{size}"
    if path is not None and "·" not in label:
        measured = dir_size_gb(Path(path))
        if measured:
            label = f"{label} · {measured}"
    return label


def parse_model_label(label: str) -> Tuple[str, str, str]:
    """Extract (friendly_name, language_tag, size) from a model label.

    Handles labels like:
      "★ ivrit-ai turbo v3 [local] — Hebrew · 1.6 GB"
      "distil-large-v3 [hub] — English · 1.5 GB"
    Returns (friendly, lang_tag, size_str).
    """
    # Strip star prefix
    text = label.lstrip("★ ")
    # Split on " — " to separate name+source from metadata
    if " — " in text:
        name_part, meta_part = text.split(" — ", 1)
    else:
        name_part = text
        meta_part = ""

    # Remove [local], [hub], [cached], [download] tags from name
    friendly = re.sub(r"\s*\[(local|hub|cached|download)\]\s*", " ", name_part).strip()

    # Parse metadata: "Hebrew · 3.1 GB" or "Multilingual"
    lang_tag = "Multilingual"
    size_str = ""
    if meta_part:
        parts = [p.strip() for p in meta_part.split("·")]
        if parts:
            lang_tag = parts[0]
        if len(parts) > 1:
            size_str = parts[1]

    return friendly, lang_tag, size_str
