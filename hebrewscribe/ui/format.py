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

from hebrewscribe.core.utils import VIDEO_EXTENSIONS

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
            # are pulled into the RTL run and render scrambled.
            return chr(0x202B) + name + chr(0x202C) + chr(0x200E)
        if (0x41 <= o <= 0x5A) or (0x61 <= o <= 0x7A) or o >= 0xC0:
            return name  # first strong character is LTR
    return name


def file_kind(path_str: str) -> str:
    """Which mark a queue row shows beside a file's name: "video" or "audio".

    Read off the extension, which is all the queue knows before a run opens
    the file, and audio is the answer for anything unrecognised — the mark
    says what the file looks like, and a sound file is the safe reading.
    """
    return ("video" if Path(path_str).suffix.lower() in VIDEO_EXTENSIONS
            else "audio")


def _open_path(path: Path) -> None:
    """Open a file or folder using the OS default handler. Cross-platform."""
    if sys.platform == "win32":
        os.startfile(str(path))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


def reveal_path(path: Path) -> None:
    """Open a window on the folder holding *path*, with the file selected.

    Windows and macOS can highlight the file; elsewhere the folder alone is
    what a file manager can be asked for. A file that is no longer there
    also falls back to its folder, which is still where the user was going.
    """
    folder = Path(path).parent
    if not Path(path).exists():
        _open_path(folder)
        return
    if sys.platform == "win32":
        # Explorer answers a non-zero exit code even when it opens the
        # window, so the call is fire-and-forget.
        subprocess.Popen(["explorer", f"/select,{path}"])
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-R", str(path)])
    else:
        _open_path(folder)
