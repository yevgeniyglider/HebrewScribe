"""Display-side helpers: the UI font, bidi wrapping, display names, and
opening paths in the OS shell.

Everything here exists for a screen or a desktop, which is why it lives in
the ui package: the engine deals in codes and paths, and what a person sees
of them is composed on this side.
"""

import logging
import os
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger("HebrewScribe")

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


def _open_path(path: Path) -> None:
    """Open a file or folder using the OS default handler. Cross-platform."""
    if sys.platform == "win32":
        os.startfile(str(path))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


def progress_bar_text(percent: float, width: int = 14) -> str:
    """Render a compact unicode progress bar with sub-character resolution.

    Uses Unicode block elements for smooth 1/8-character granularity:
    █ (full), ▉-▏ (7/8..1/8), ░ (empty).
    """
    if percent < 0:
        return ""
    percent = min(100.0, percent)
    # Total units = width * 8 (each character has 8 sub-steps)
    total_units = width * 8
    filled_units = int(round(percent / 100.0 * total_units))
    full_chars = filled_units // 8
    remainder = filled_units % 8
    # Sub-character blocks: index 0=empty, 1=▏(1/8), ... 7=▉(7/8)
    _PARTIALS = ["", "▏", "▎", "▍", "▌", "▋", "▊", "▉"]
    partial = _PARTIALS[remainder] if remainder > 0 else ""
    empty = width - full_chars - (1 if partial else 0)
    bar = "█" * full_chars + partial + "░" * max(0, empty)
    return f"{bar} {percent:.0f}%"
