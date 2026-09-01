"""Icon loader for the app's PNG icons: the toolbar's, and the marks a
queue row carries beside a file name.

Loads pre-rendered PNG icons at the appropriate DPI scale.
Falls back gracefully to None if icons are missing (callers
show text-only buttons in that case).

Icons are rendered from SVGs by scripts/render_icons.py at build time.
"""

import logging
import tkinter as tk
from pathlib import Path
from typing import Dict, Optional

logger = logging.getLogger("HebrewScribe")

# Module-level cache — PhotoImage instances must be kept alive or tkinter
# garbage-collects them and shows blank widgets.
_icon_cache: Dict[str, "tk.PhotoImage"] = {}

# Which rendered scale each icon resolves to, so the filesystem is probed once
# per icon rather than on every load.
_suffix_cache: Dict[tuple, str] = {}

# Directory containing the rendered PNG icons (same directory as this __init__.py)
_ICON_DIR = Path(__file__).parent


def _best_suffix(name: str, dpi_scale: float) -> str:
    """The nearest scale for *name* that has a rendered PNG.

    A scale whose files are absent must not win: it would displace one that
    exists and then fall back to 1x, below the scale it displaced — a 1.33
    display would drop from 1_5x to 1x. Memoised so the probing costs a few
    stat calls per icon rather than per call.
    """
    cached = _suffix_cache.get((name, dpi_scale))
    if cached is not None:
        return cached
    best, best_dist = "1x", float("inf")
    for scale_val, suffix in _SCALES:
        if not (_ICON_DIR / f"{name}_{suffix}.png").exists():
            continue
        dist = abs(dpi_scale - scale_val)
        if dist < best_dist:
            best, best_dist = suffix, dist
    _suffix_cache[(name, dpi_scale)] = best
    return best


# Available scale factors and their filename suffixes.
# 1.25 covers Windows' 125% setting, the most common non-integer scale. It
# needs its own entry because 1.25 sits exactly between 1x and 1.5x: with no
# match of its own, which one wins is decided by rounding noise in the
# reported DPI, and either answer is 20% off the surrounding UI. A scale with
# no rendered PNG falls back to 1x in load_icon below.
_SCALES = [
    (1.0, "1x"),
    (1.25, "1_25x"),
    (1.5, "1_5x"),
    (2.0, "2x"),
    (3.0, "3x"),
]


def load_icon(name: str, dpi_scale: float = 1.0) -> Optional["tk.PhotoImage"]:
    """Load a toolbar icon PNG at the appropriate DPI scale.

    Selects the nearest available scale factor to match the current
    display DPI. Returns None if the icon file is missing (graceful
    degradation to text-only buttons).

    Args:
        name: Icon base name without extension (e.g., "add-file")
        dpi_scale: Current display DPI scale factor (1.0 = 96 DPI)

    Returns:
        tk.PhotoImage instance (cached) or None if not found
    """
    cache_key = f"{name}@{dpi_scale}"
    if cache_key in _icon_cache:
        return _icon_cache[cache_key]

    best_suffix = _best_suffix(name, dpi_scale)

    # Try the best scale, then fall back to 1x
    for suffix in (best_suffix, "1x"):
        icon_path = _ICON_DIR / f"{name}_{suffix}.png"
        if icon_path.exists():
            try:
                img = tk.PhotoImage(file=str(icon_path))
                _icon_cache[cache_key] = img
                return img
            except Exception:
                logger.debug("Failed to load icon %s", icon_path, exc_info=True)
                return None

    # Icon not found — caller falls back to text-only
    return None


def load_icon_faded(name: str, dpi_scale: float = 1.0,
                    background: str = "#f0f0f0",
                    strength: float = 0.55) -> Optional["tk.PhotoImage"]:
    """A washed-out rendering of *name*, for a disabled control.

    Tk dithers a disabled button's image into a checkerboard; blending the
    glyph toward the face it sits on keeps its shape at reduced weight.
    *background* is that face's colour, *strength* how far toward it the
    glyph fades. Fully transparent pixels stay transparent.
    """
    cache_key = f"{name}@{dpi_scale}~{background}:{strength}"
    if cache_key in _icon_cache:
        return _icon_cache[cache_key]
    base = load_icon(name, dpi_scale)
    if base is None:
        return None
    try:
        face = background.lstrip("#")
        fr, fg, fb = (int(face[0:2], 16), int(face[2:4], 16),
                      int(face[4:6], 16))
        width, height = base.width(), base.height()
        img = tk.PhotoImage(width=width, height=height)
        clear = []
        rows = []
        for y in range(height):
            row = []
            for x in range(width):
                if base.tk.call(str(base), "transparency", "get", x, y):
                    clear.append((x, y))
                    row.append("#000000")
                    continue
                r, g, b = base.get(x, y)
                row.append("#%02x%02x%02x" % (
                    int(r + (fr - r) * strength),
                    int(g + (fg - g) * strength),
                    int(b + (fb - b) * strength)))
            rows.append("{" + " ".join(row) + "}")
        img.put(" ".join(rows))
        for x, y in clear:
            img.tk.call(str(img), "transparency", "set", x, y, 1)
    except Exception:
        logger.debug("Failed to fade icon %s", name, exc_info=True)
        return None
    _icon_cache[cache_key] = img
    return img
