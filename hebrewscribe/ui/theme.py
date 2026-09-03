"""Modern flat ttk theme and color system (self-contained, no external dependency)."""

import logging
import sys

logger = logging.getLogger("HebrewScribe")


# --- Platform-adaptive font sizing ---
# SF Pro (macOS) renders ~8% taller than Segoe UI (Windows) at the same pt size.
_FONT_SIZE_OFFSET = -1 if sys.platform == "darwin" else 0

def _fs(base: int) -> int:
    """Adjust a font point size for the current platform."""
    return max(7, base + _FONT_SIZE_OFFSET)


# --- Platform-adaptive layout ---
PAD_TOOLBAR_GAP = 6 if sys.platform == "darwin" else 8

# --- Platform-adaptive row height ---
_BASE_ROWHEIGHT = 26 if sys.platform == "darwin" else 28


class Colors:
    """Centralized color palette for HebrewScribe UI.

    All GUI colors are defined here. No hex literals should appear in app.py
    or widgets.py — use Colors.CONSTANT_NAME instead.

    Brand accent colors are fixed project branding — do not change them.
    """

    # --- Surface hierarchy (light to dark) ---
    BG_PRIMARY = "#fafafa"         # window/frame background
    BG_CARD = "#f6f7f9"            # card/panel fill (warmed from #f5f7fa)
    BG_CARD_ALT = "#f0f2f5"        # alternate card (hover, nested)
    BG_ELEVATED = "#ffffff"        # treeview, inputs (highest surface)
    BG_STRIPE = "#f7f7f7"          # treeview alternating row

    # --- Borders ---
    BORDER_CARD = "#e0e4ea"        # card outlines
    BORDER_SEPARATOR = "#d0d4da"   # explicit dividers
    BORDER_FIELD = "#767676"       # entry/combobox/checkbox boundaries (3:1 minimum)
    MENU_BORDER = "#a0a0a0"        # chip-menu edge on the dialog ground
    MENU_SEPARATOR = "#e1e4e8"     # chip-menu row dividers
    BORDER_LIGHT = "#e0e0e0"       # separator, progress track background

    # --- Sash grip (panel splitter affordance) ---
    SASH_GRIP = "#c8cdd5"            # pill at rest — cool grey, border family
    SASH_GRIP_HOVER = "#a8b0bc"      # pill on hover — darker to confirm interactivity
    SASH_BG_HOVER = "#e8ecf0"        # sash zone on hover
    # Sash background at rest = BG_PRIMARY (invisible seam, Apple Split View pattern)

    # --- Text hierarchy ---
    TEXT_PRIMARY = "#1a1a1a"       # headings, body
    TEXT_HEADING = "#333333"       # heading variant (slightly lighter)
    TEXT_SECONDARY = "#555555"     # labels, descriptions
    TEXT_TERTIARY = "#636363"      # hints, low-emphasis
    TEXT_MUTED = "#666666"         # idle/muted text
    TEXT_DISABLED = "#a0a0a0"      # truly disabled
    TEXT_PLACEHOLDER = "#c0c0c0"   # placeholder icons
    TEXT_EMPTY_STATE = "#7b8593"   # the empty list's own message

    # --- Brand accent (fixed branding — do not change) ---
    ACCENT = "#2a5cdb"
    ACCENT_HOVER = "#4a7aef"
    ACCENT_PRESS = "#1a44b0"
    # 3:1 on the card: an affordance boundary, not a decoration.
    CHIP_UNDERLINE = "#6f8ed0"     # underline bar beneath sentence chips
    ACCENT_FADED = "#9db4ea"       # the About drawing's fade: between the chip underline and the running-row blue

    # --- Button styles ---
    BTN_SECONDARY_BG = "#e8e8e8"
    BTN_SECONDARY_HOVER = "#d4d4d4"
    BTN_SECONDARY_PRESS = "#c0c0c0"
    BTN_DISABLED_BG = "#f0f0f0"
    BTN_DISABLED_FG = "#a0a0a0"

    # Disabled-primary must read as "unavailable" like every other disabled
    # button: a desaturated tint of the accent, never a shade dark enough to
    # pass for a live control.
    BTN_PRIMARY_DISABLED_BG = "#dfe5ee"
    BTN_PRIMARY_DISABLED_FG = "#a0a0a0"

    # 5.3:1 on the chip face; the lighter red sat below AA for the
    # one control whose label must always be readable.
    BTN_DESTRUCTIVE_FG = "#b91c1c"
    BTN_DESTRUCTIVE_HOVER = "#fee2e2"
    BTN_DESTRUCTIVE_PRESS = "#fecaca"

    # --- Semantic status ---
    STATUS_IDLE_BG = "#e8ecf0"     # refined from #f0f0f0 for better contrast
    STATUS_IDLE_FG = "#666666"
    # The tint of a finished row whose transcript the pane is
    # showing: the green family, the same state Done speaks in.
    STATUS_READING_BG = "#e9f5ee"

    STATUS_RUNNING_BG = "#d6e2f9"
    STATUS_RUNNING_FG = "#1a3a7a"

    STATUS_PAUSED_BG = "#fef3c7"
    STATUS_PAUSED_FG = "#92400e"
    STATUS_PAUSED_BORDER = "#f0d98c"  # amber card edge and border
    STATUS_PAUSED_ROW_BG = "#fdf6e3"  # queue row of the file a pause holds
    STATUS_PAUSED_RAIL = "#d9a441"    # the run card's edge while paused
    STATUS_PAUSED_BAR = "#c8a253"     # the run card's bars while paused
    STATUS_STOPPED_RAIL = "#b9c2d0"   # result card edge of a run the user ended
    COPY_STRIP_BG = "#f0f2f5"      # the text panel's bottom edge

    STATUS_SUCCESS_BG = "#dcfce7"
    STATUS_SUCCESS_FG = "#166534"

    STATUS_ERROR_BG = "#fee2e2"
    STATUS_ERROR_FG = "#991b1b"

    STATUS_WARNING_FG = "#996600"

    # --- The self-test's report ---
    LOG_PASS_FG = "#22883a"        # selftest pass
    LOG_FAIL_FG = "#cc3333"        # selftest fail

    # --- Interactive highlights ---
    HIGHLIGHT_FLASH = "#e8f0fe"    # row flash after reorder
    HIGHLIGHT_HOVER = "#eef2ff"    # row hover in treeview

    # --- Card interactive states (model cards) ---
    CARD_SELECTED_BG = "#e0ecff"
    CARD_SELECTED_BORDER = "#2a5cdb"
    CARD_HOVER_BG = "#eef2f7"
    CARD_DEFAULT_BG = "#f6f7f9"    # matches BG_CARD
    CARD_DEFAULT_BORDER = "#e0e4ea"
    CARD_RECOMMENDED_BG = "#eff6ff"

    # --- Tooltip ---
    TOOLTIP_BG = "#1a1a1a"
    TOOLTIP_FG = "#f0f0f0"

    # --- Scrollbar ---
    SCROLLBAR_BG = "#e8e8e8"
    # The channel a progress fill runs in. Its own colour: sharing the
    # button face's gray made every trough read as a control.
    PROGRESS_TROUGH = "#d7dde9"
    SCROLLBAR_THUMB = "#8a8a8a"    # solid thumb (3:1 on the window ground)
    SCROLLBAR_TROUGH = "#f5f5f5"
    SCROLLBAR_ACTIVE = "#6e6e6e"

    # --- Action bar shadow gradient (top to bottom, painted above action bar) ---
    SHADOW_LIGHT = "#e8e8e8"
    SHADOW_MED = "#e0e0e0"
    SHADOW_DARK = "#d8d8d8"


def install_modern_theme(dpi_scale: float = 1.0) -> None:
    """Register a flat, modern ttk theme and apply it.

    Inspired by Azure/Sun Valley but hand-rolled to avoid external deps.
    Transforms comboboxes, buttons, scrollbars, notebook tabs, treeview,
    progress bars, and checkbuttons from Win32-era to contemporary flat look.

    Args:
        dpi_scale: DPI scale factor (1.0 = 96 DPI). Pixel values in the
            theme (rowheight, scrollbar width, sash thickness, progress bar
            thickness) are multiplied by this factor.
    """
    # Import tkinter here so Colors can be imported without a display
    from tkinter import ttk

    from hebrewscribe.ui.format import SYSTEM_FONT

    def _s(px: int) -> int:
        return round(px * dpi_scale)

    style = ttk.Style()

    # Base theme: clam on all platforms. Aqua (macOS native) conflicts with
    # system dark mode: aqua inherits the system foreground colors (light text
    # for dark mode) while this theme forces light backgrounds, producing
    # invisible text — so clam is used everywhere.
    base_theme = "clam"

    try:
        style.theme_create("modern", parent=base_theme, settings={

            # --- Global defaults ---
            ".": {
                "configure": {
                    "background": Colors.BG_PRIMARY,
                    "foreground": Colors.TEXT_PRIMARY,
                    "borderwidth": 0,
                    "focusthickness": 0,
                    "font": (SYSTEM_FONT, _fs(10)),
                },
            },

            # --- Frames ---
            "TFrame": {
                "configure": {"background": Colors.BG_PRIMARY},
            },
            "TLabelframe": {
                "configure": {"background": Colors.BG_PRIMARY, "borderwidth": 0},
            },

            # --- Labels ---
            "TLabel": {
                "configure": {
                    "background": Colors.BG_PRIMARY,
                    "foreground": Colors.TEXT_PRIMARY,
                    "padding": (0, 2),
                },
            },

            # --- Buttons ---
            "TButton": {
                "configure": {
                    "background": Colors.BTN_SECONDARY_BG,
                    "foreground": Colors.TEXT_PRIMARY,
                    "borderwidth": 1,
                    "relief": "flat",
                    "padding": (12, 5),
                    "anchor": "center",
                    "font": (SYSTEM_FONT, _fs(10)),
                },
                "map": {
                    "background": [
                        ("active", Colors.BTN_SECONDARY_HOVER),
                        ("disabled", Colors.BTN_DISABLED_BG),
                    ],
                    "foreground": [
                        ("disabled", Colors.BTN_DISABLED_FG),
                    ],
                    "relief": [
                        ("pressed", "flat"),
                        ("active", "flat"),
                    ],
                },
            },

            # --- Combobox ---
            "TCombobox": {
                "configure": {
                    "selectbackground": Colors.ACCENT,
                    "selectforeground": "white",
                    "fieldbackground": Colors.BG_ELEVATED,
                    "background": Colors.BG_ELEVATED,
                    "borderwidth": 1,
                    "padding": (6, 4),
                    "arrowsize": 14,
                    # Kill clam's 3D bevel: flat 1px border, muted arrow
                    "bordercolor": Colors.BORDER_FIELD,
                    "lightcolor": Colors.BG_ELEVATED,
                    "darkcolor": Colors.BG_ELEVATED,
                    "arrowcolor": Colors.TEXT_SECONDARY,
                },
                "map": {
                    "fieldbackground": [("readonly", Colors.BG_ELEVATED)],
                    "selectbackground": [("readonly", Colors.BG_ELEVATED)],
                    "selectforeground": [("readonly", Colors.TEXT_PRIMARY)],
                    "foreground": [("readonly", Colors.TEXT_PRIMARY)],
                },
            },

            # --- Entry ---
            "TEntry": {
                "configure": {
                    "fieldbackground": Colors.BG_ELEVATED,
                    "borderwidth": 1,
                    "padding": (6, 4),
                    "selectbackground": Colors.ACCENT,
                    "selectforeground": "white",
                    "bordercolor": Colors.BORDER_FIELD,
                    "lightcolor": Colors.BG_ELEVATED,
                    "darkcolor": Colors.BG_ELEVATED,
                },
            },

            # --- Checkbutton ---
            "TCheckbutton": {
                "configure": {
                    "background": Colors.BG_PRIMARY,
                    "foreground": Colors.TEXT_PRIMARY,
                    "indicatormargin": (1, 1, 4, 1),
                    "padding": (0, 2),
                },
                "map": {
                    "background": [("active", Colors.BG_CARD_ALT)],
                },
            },

            # A checkbox standing on a card rather than on the window
            # ground. Only the fill differs: a checkbox that keeps the
            # window's background inside a card shows as a pale patch
            # around itself.
            "Card.TCheckbutton": {
                "configure": {"background": Colors.BG_CARD},
                "map": {"background": [("active", Colors.BG_CARD_ALT)]},
            },

            # --- Notebook (tabs) ---
            "TNotebook": {
                "configure": {
                    "background": Colors.BG_PRIMARY,
                    "borderwidth": 0,
                    "tabmargins": (2, 4, 2, 0),
                    "bordercolor": Colors.BORDER_CARD,
                    "lightcolor": Colors.BG_PRIMARY,
                },
            },
            "TNotebook.Tab": {
                "configure": {
                    "background": Colors.BTN_SECONDARY_BG,
                    "foreground": Colors.TEXT_SECONDARY,
                    "padding": (14, 6),
                    "font": (SYSTEM_FONT, _fs(10)),
                },
                "map": {
                    "background": [
                        ("selected", Colors.BG_PRIMARY),
                        ("active", Colors.BG_CARD_ALT),
                    ],
                    "foreground": [
                        ("selected", Colors.TEXT_PRIMARY),
                    ],
                    "expand": [
                        ("selected", (1, 1, 1, 0)),
                    ],
                },
            },

            # --- Treeview ---
            "Treeview": {
                "configure": {
                    "background": Colors.BG_ELEVATED,
                    "foreground": Colors.TEXT_PRIMARY,
                    "fieldbackground": Colors.BG_ELEVATED,
                    "borderwidth": 0,
                    "rowheight": _s(_BASE_ROWHEIGHT),
                    "font": (SYSTEM_FONT, _fs(10)),
                    "bordercolor": Colors.BORDER_CARD,
                    "lightcolor": Colors.BG_ELEVATED,
                    "darkcolor": Colors.BG_ELEVATED,
                },
                "map": {
                    "background": [("selected", Colors.STATUS_RUNNING_BG)],
                    "foreground": [("selected", Colors.STATUS_RUNNING_FG)],
                },
            },
            "Treeview.Heading": {
                "configure": {
                    "background": Colors.BG_CARD_ALT,
                    "foreground": Colors.TEXT_SECONDARY,
                    "borderwidth": 0,
                    "relief": "flat",
                    "font": (SYSTEM_FONT, _fs(9), "bold"),
                    # The same 4px the cells inset their text by, so a
                    # heading sits flush over its column's values at
                    # either anchor.
                    "padding": (4, 4),
                },
                "map": {
                    "background": [("active", Colors.BTN_SECONDARY_BG)],
                },
            },

            # --- Scrollbar ---
            "Vertical.TScrollbar": {
                "configure": {
                    "background": Colors.SCROLLBAR_THUMB,
                    "troughcolor": Colors.SCROLLBAR_TROUGH,
                    "borderwidth": 0,
                    # In clam the arrow size is what sets the bar's cross
                    # dimension; the "width" option is inert.
                    "arrowsize": _s(12),
                    "arrowcolor": "#ffffff",
                    "bordercolor": Colors.SCROLLBAR_THUMB,
                    "lightcolor": Colors.SCROLLBAR_THUMB,
                    "darkcolor": Colors.SCROLLBAR_THUMB,
                },
                "map": {
                    "background": [
                        ("active", Colors.SCROLLBAR_ACTIVE),
                        ("disabled", Colors.BG_CARD_ALT),
                    ],
                },
            },
            "Horizontal.TScrollbar": {
                "configure": {
                    "background": Colors.SCROLLBAR_THUMB,
                    "troughcolor": Colors.SCROLLBAR_TROUGH,
                    "borderwidth": 0,
                    # In clam the arrow size is what sets the bar's cross
                    # dimension; the "width" option is inert.
                    "arrowsize": _s(12),
                    "arrowcolor": "#ffffff",
                    "bordercolor": Colors.SCROLLBAR_THUMB,
                    "lightcolor": Colors.SCROLLBAR_THUMB,
                    "darkcolor": Colors.SCROLLBAR_THUMB,
                },
                "map": {
                    "background": [
                        ("active", Colors.SCROLLBAR_ACTIVE),
                        ("disabled", Colors.BG_CARD_ALT),
                    ],
                },
            },

            # --- Progressbar ---
            # clam draws the trough and the bar from bordercolor/lightcolor/
            # darkcolor, which "borderwidth": 0 does not reach: without them
            # both carry a dark outline. Setting each to the fill it belongs
            # to is what makes the bar the flat track it is meant to be.
            "Horizontal.TProgressbar": {
                "configure": {
                    "background": Colors.ACCENT,
                    "troughcolor": Colors.PROGRESS_TROUGH,
                    "bordercolor": Colors.PROGRESS_TROUGH,
                    "lightcolor": Colors.ACCENT,
                    "darkcolor": Colors.ACCENT,
                    "borderwidth": 0,
                    "thickness": _s(14),
                },
            },
            # The same bar while the run is paused. A named style, so the
            # pause swaps it rather than repainting three options by hand.
            "Paused.Horizontal.TProgressbar": {
                "configure": {
                    "background": Colors.STATUS_PAUSED_BAR,
                    "troughcolor": Colors.PROGRESS_TROUGH,
                    "bordercolor": Colors.PROGRESS_TROUGH,
                    "lightcolor": Colors.STATUS_PAUSED_BAR,
                    "darkcolor": Colors.STATUS_PAUSED_BAR,
                    "borderwidth": 0,
                    "thickness": _s(14),
                },
            },

            # --- Separator ---
            "TSeparator": {
                "configure": {
                    "background": Colors.BORDER_LIGHT,
                },
            },

            # --- Panedwindow ---
            "TPanedwindow": {
                "configure": {
                    "background": Colors.BG_PRIMARY,
                },
            },
            "Sash": {
                "configure": {
                    "sashthickness": _s(8),
                    "gripcount": 0,
                },
            },
        })

    except Exception:
        logger.error("Failed to create modern ttk theme", exc_info=True)
        raise

    style.theme_use("modern")
    try:
        _install_check_indicator(style, _s)
    except Exception:
        # Non-fatal: clam's stock indicator remains.
        logger.warning("Could not install modern checkbutton indicator",
                       exc_info=True)
    try:
        _install_flat_progressbar(style)
    except Exception:
        # Non-fatal: clam's inset bar remains.
        logger.warning("Could not install flat progressbar elements",
                       exc_info=True)
    logger.debug("Applied modern ttk theme (base: clam)")


def _install_flat_progressbar(style) -> None:
    """Swap clam's progressbar elements for the default theme's flat ones.

    clam draws both the trough and the fill with a border of their own, so
    the fill floats three pixels inside its channel whatever borderwidth
    the style asks for. The default theme's elements honour it, and the
    fill runs edge to edge. The Paused style derives from the same layout,
    so both bars follow.
    """
    # The leaf names must stay "trough" and "pbar": the widget finds the
    # fill element by that name to size it with the value, and any other
    # name leaves the fill at its natural width.
    style.element_create("Flat.trough", "from", "default",
                         "Progressbar.trough")
    style.element_create("Flat.pbar", "from", "default",
                         "Progressbar.pbar")
    style.layout("Horizontal.TProgressbar",
                 [("Flat.trough", {"sticky": "nswe", "children":
                   [("Flat.pbar", {"side": "left", "sticky": "ns"})]})])


# PhotoImages must outlive this function or Tk silently drops them.
_CHECK_IMAGES: list = []


def _install_check_indicator(style, _s) -> None:
    """Replace clam's X-in-a-box Checkbutton indicator with a check-in-square.

    An X in a box reads as "excluded", not "on". Images are drawn in code
    with PhotoImage.put — self-contained, DPI-scaled, no asset pipeline.
    Requires a live Tk root (install_modern_theme runs with one).
    """
    import tkinter as tk

    size = _s(15)
    gap = _s(5)  # transparent spacing between the box and the label

    def _draw(fill, border, check=None):
        img = tk.PhotoImage(width=size + gap, height=size)
        img.put(fill, to=(0, 0, size, size))
        img.put(border, to=(0, 0, size, 1))
        img.put(border, to=(0, size - 1, size, size))
        img.put(border, to=(0, 0, 1, size))
        img.put(border, to=(size - 1, 0, size, size))
        if check:
            t = max(2, size // 7)
            x0, y0 = round(size * 0.22), round(size * 0.48)
            x1, y1 = round(size * 0.42), round(size * 0.68)
            x2, y2 = round(size * 0.78), round(size * 0.28)
            for xa, ya, xb, yb in ((x0, y0, x1, y1), (x1, y1, x2, y2)):
                steps = max(1, xb - xa)
                for i in range(steps + 1):
                    x = xa + i
                    y = ya + round(i * (yb - ya) / steps)
                    img.put(check, to=(x, max(0, y - t + 1), x + 1, min(size, y + 1)))
        _CHECK_IMAGES.append(img)
        return img

    img_off = _draw(Colors.BG_ELEVATED, Colors.BORDER_FIELD)
    img_on = _draw(Colors.ACCENT, Colors.ACCENT, check="white")
    img_dis_off = _draw(Colors.BTN_DISABLED_BG, Colors.BORDER_LIGHT)
    img_dis_on = _draw(Colors.TEXT_PLACEHOLDER, Colors.TEXT_PLACEHOLDER,
                       check="white")

    style.element_create(
        "Modern.Checkbutton.indicator", "image", img_off,
        ("disabled selected", img_dis_on),
        ("disabled", img_dis_off),
        ("selected", img_on),
        sticky="",
    )
    style.layout("TCheckbutton", [
        ("Checkbutton.padding", {"sticky": "nswe", "children": [
            ("Modern.Checkbutton.indicator", {"side": "left", "sticky": ""}),
            ("Checkbutton.focus", {"side": "left", "sticky": "w", "children": [
                ("Checkbutton.label", {"sticky": "nswe"}),
            ]}),
        ]}),
    ])
