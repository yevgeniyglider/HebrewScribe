import logging
import os
import queue
from collections import deque
import re
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import tkinter as tk
from tkinter import filedialog, font as tkfont, messagebox, ttk

from hebrewscribe.core.utils import (
    AUDIO_EXTENSIONS, LANGUAGE_OPTIONS, OUTPUT_FORMATS,
    plural,
    is_package_installed,
    ffmpeg_available, probe_duration_seconds, probe_output_dir,
    download_percent,
    format_hms, get_log_dir, setup_logging,
)
from hebrewscribe.ui.format import (
    LANGUAGE_DISPLAY, SYSTEM_FONT, _open_path, bidi_name, file_kind,
    reveal_path,
)
from hebrewscribe.core.events import EVENT_KINDS
from hebrewscribe.core.outputs import write_atomic
from hebrewscribe.core.session import (
    CANCELLED, DONE, FAILED, QUEUED, RUNNING, STATUS_CODES,
    FileQueue, TranscriptionSession,
)
from hebrewscribe.ui import presenter
from hebrewscribe.ui.eta import EtaSmoother
from hebrewscribe.core.settings import (
    CONFIG_DEFAULTS, SPEED_PRESETS as ENGINE_SPEED_PRESETS, load_config,
    save_config,
)
from hebrewscribe.core import engines
from hebrewscribe.core.models import (
    KNOWN_MODELS,
    dir_size_bytes, format_gb, model_lang, superseded_by,
    get_primary_model_cache_dir, faster_whisper_repo,
)
from hebrewscribe.ui.model_labels import (
    friendly_label, parse_model_label, recommended_display_name,
)
from hebrewscribe.core.worker import (
    RunOptions, SelfTestResult, SELFTEST_CHECK_COUNT,
    cached_model_dir, delete_cached_model, run_selftest,
)
from hebrewscribe.core.power import SleepInhibitor
from hebrewscribe.ui.theme import (
    install_modern_theme, Colors as C, _fs, PAD_TOOLBAR_GAP,
)
from hebrewscribe.ui.icons import load_icon, load_icon_faded
from hebrewscribe.ui.widgets import ToolTip, TaskbarProgress

_HAS_SOUNDDEVICE = False
try:
    import sounddevice as _sd  # noqa: F401 — availability check only
    _HAS_SOUNDDEVICE = True
except (ImportError, OSError):
    # OSError: sounddevice imports but raises when the PortAudio binary
    # fails to load (e.g. a broken frozen bundle) — degrade to no recording
    # instead of killing the whole windowed app at startup.
    pass

# Disable pyannote's default-on telemetry before anything can import it
# (pyannote 4.x posts to otel.pyannote.ai unless this is set). setdefault:
# an explicit user opt-in via the env var is respected.
os.environ.setdefault("PYANNOTE_METRICS_ENABLED", "false")

# Located, not imported: pyannote.audio pulls torch, which would add seconds
# to every launch of the bundled app. A present-but-broken install surfaces at
# batch start via the worker's degrade-to-no-labels path.
_HAS_PYANNOTE = is_package_installed("pyannote.audio")

APP_TITLE = "HebrewScribe"

logger = logging.getLogger(APP_TITLE)


# ---------------------------------------------------------------------------
# Audio queue columns
# ---------------------------------------------------------------------------

# Width and minimum width of each queue column, in pixels at 100% DPI; every
# value is scaled for the display. "#0" is the tree column, which is what
# lets a row carry a file-type icon beside its name, and it is the sole
# stretch column: it takes whatever the panel has left over, and the rest
# form a fixed budget.
QUEUE_COLUMNS = {
    # File's minimum covers the row's picture — grip, file-type mark and the
    # gaps around them — and still leaves a name worth reading beside it.
    "#0": (232, 150),
    "length": (80, 60),
    # Wide enough for its longest word, "Identifying speakers" — a status
    # that clips is a status that cannot be read.
    "status": (145, 100),
    # Wide enough for its longest offer, "Show in folder".
    "transcript": (100, 70),
}

# The row whose transcript the pane is showing. Not an engine status: it
# says what the display is doing, and only a finished file can be read.
READING = "reading"

# A file whose length could not be read at all: no audio stream, no bytes,
# or no longer where it was. Not an engine status either — the run has not
# reached it — but a row that looks exactly like a file still being probed
# tells the user nothing until a run fails on it.
UNREADABLE = "unreadable"

# The file in hand while the run is paused. Not an engine status: a pause is
# a state of the run, so the queue goes on holding the file as running and
# only the word the row shows moves.
PAUSED = "paused"

# How long a quit waits for a cancelled run to put its file down. Loading a
# model cannot be interrupted, so the wait is bounded rather than open: a run
# still inside that is writing nothing a quit could damage.
QUIT_STOP_TIMEOUT_S = 5.0

# The value columns, in the order the tree carries them — "#0" is the tree
# column and holds the file name.
QUEUE_VALUE_COLUMNS = tuple(key for key in QUEUE_COLUMNS if key != "#0")

# Where the Transcript column lands in a click. A ttk.Treeview cannot host a
# widget, so the column's offer is text and the click is placed by column.
# Read off the order above, so reordering the columns moves the click too.
TRANSCRIPT_COLUMN = f"#{QUEUE_VALUE_COLUMNS.index('transcript') + 1}"

# The narrowest the panel ever gives the queue: 483 px, measured at 100% DPI
# with the run panel open at the app's minimum window width, less 4 px for the
# treeview's own border. It is roomier everywhere else — 575 px with the run
# panel open at the default window size, 712 px idle there — so budgeting for
# the tightest state covers them all. The fixed columns plus the File column's
# minimum stay inside this, so a horizontal scrollbar means a column is
# genuinely cut off.
QUEUE_COLUMN_BUDGET_PX = 479

# The view may miss the widget by a few pixels — the treeview's border, and
# rounding when the sizes are scaled — without any content falling outside.
QUEUE_OVERFLOW_SLACK_PX = 8

# How far the pointer travels before a press on a row becomes a drag. Below
# it the press is a click, which is what selects a row and what opens a
# finished file's transcripts.
DRAG_THRESHOLD_PX = 5

# The clear space either side of a queue row's file-type mark, in pixels at
# 100% DPI: it separates the mark from the drag grip on its left and from the
# file name on its right. Tk sets the name flush against the row's image, so
# the second gap is part of the picture rather than padding the tree applies.
QUEUE_ICON_GAP_PX = 8

# What a row's picture takes from the File column before its name starts:
# the picture itself, the inset the tree column draws it at, and a couple of
# pixels so an elided name never touches the column's edge.
QUEUE_NAME_INSET_PX = 18


def movable_span(movable: "list[bool]", index: int) -> "tuple[int, int]":
    """The run of positions the row at *index* may move within, inclusive.

    A row moves among the waiting rows around it, so a drop can never carry
    a file the run has finished or begun out of the place it holds.
    """
    if not movable[index]:
        return index, index
    lo = hi = index
    while lo - 1 >= 0 and movable[lo - 1]:
        lo -= 1
    while hi + 1 < len(movable) and movable[hi + 1]:
        hi += 1
    return lo, hi


def drop_index(row: int, past_the_middle: bool,
               span: "tuple[int, int]") -> int:
    """Where the insertion line sits for a pointer over *row*.

    Above that row, or below it once the pointer is past its middle, and
    always inside *span* — the line does not offer a move that would be
    refused.
    """
    lo, hi = span
    return max(lo, min(row + 1 if past_the_middle else row, hi + 1))


def order_after_drop(paths: List[str], source: int, target: int) -> List[str]:
    """The order with the row at *source* lifted out and put back at the
    insertion point *target*, counted in the original list."""
    order = list(paths)
    path = order.pop(source)
    order.insert(target - 1 if target > source else target, path)
    return order

# The plan card's rows, and the chip key each one's value carries. Every
# everyday choice a run reads is on this card and nowhere else, so this
# table is the whole list of them.
PLAN_CHIPS = {
    "Language": "plan_language",
    "Accuracy": "plan_accuracy",
    "Speakers": "plan_speakers",
    "Save as": "plan_formats",
    "Save to": "plan_save_to",
}

# How wide a sentence in the right-hand panel may run before it wraps, at
# 100% DPI. The panel holds 40% of the window, and its cards measure 388 px
# across at the app's minimum width — this leaves their padding clear.
PANEL_TEXT_WRAP_PX = 340


def hidden_scroll_px(first: float, last: float, viewport_px: int) -> float:
    """Pixels of content outside a scrollbar's visible span.

    ``first`` and ``last`` are the fractions Tk hands a scroll command, so the
    span they cover is the visible share of the whole scrollable region.
    """
    visible = min(1.0, float(last)) - max(0.0, float(first))
    if visible <= 0.0 or viewport_px <= 0:
        return 0.0
    return viewport_px * (1.0 / visible - 1.0)


def queue_overflows(first: float, last: float, viewport_px: int) -> bool:
    """True when enough content sits outside the view to be worth a bar.

    Reads the same on either axis and in any pane: ``viewport_px`` is the
    tree's width for the horizontal bar and its height for the vertical one,
    and a transcript box's height for the bar beside it. One rule decides
    whether a bar is worth showing; the panes differ only in the geometry
    call that acts on the answer.
    """
    return hidden_scroll_px(first, last, viewport_px) > QUEUE_OVERFLOW_SLACK_PX


def sync_queue_scrollbar(bar, first: float, last: float, viewport_px: int,
                         has_rows: bool = True) -> bool:
    """Track *bar* to the view it reports and show it only while content sits
    outside that view. Returns whether the bar is now shown.

    The thumb is set either way, so a bar that comes back is already in the
    right place.

    An empty queue never carries a bar. The columns can add up to more than
    the panel gives them — a running batch narrows that panel — and the view
    fractions go on reporting that overflow after the last row is gone, when
    there is nothing left to scroll to.
    """
    bar.set(first, last)
    shown = bool(has_rows) and queue_overflows(first, last, viewport_px)
    if shown:
        bar.grid()
    else:
        bar.grid_remove()
    return shown


def sync_transcript_scrollbar(bar, text, first, last) -> bool:
    """Track *bar* to the view *text* reports and show it only while the
    transcript runs past the bottom of the box. Returns whether it is shown.

    The bar is packed **before** the box, so it takes its width out of the
    cavity first and the box is offered what is left. Packed the other way
    round, a box that asks for more width than its pane has leaves nothing
    for the bar, and no amount of text can bring it on screen.

    The queue's bars are gridded and these are packed, so the two share the
    decision — :func:`queue_overflows` — and nothing else. Calling the
    queue's own helper on a packed bar raises, and unhooks the bar from its
    geometry manager on the way out, which loses it for the rest of the run.
    """
    bar.set(first, last)
    # A box Tk has not laid out yet answers 1, and a bar decided on that
    # would be put on screen before the pane it belongs to is.
    height = text.winfo_height()
    wanted = height > 1 and queue_overflows(first, last, height)
    shown = bool(bar.winfo_manager())
    if wanted and not shown:
        bar.pack(side="right", fill="y", before=text)
    elif shown and not wanted:
        bar.pack_forget()
    return wanted


class TranscriberApp(tk.Tk):
    def __init__(self):
        super().__init__()
        # Held back until it has something to show; _reveal() puts it on
        # screen at the end of this method. This has to stay above the icon
        # below: setting the icon is what first puts the window on screen, at
        # Tk's own default size, and the size and widgets set here only reach
        # it at the first idle cycle, which is after this method returns.
        self.withdraw()
        self.title(APP_TITLE)

        # Set window icon (title bar + taskbar)
        self._icon_path: Optional[str] = None
        try:
            # Running from source this file sits at hebrewscribe/ui/app.py,
            # so the repository root — where icon.ico lives — is three
            # levels up.
            _base = getattr(sys, '_MEIPASS', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
            _ico = os.path.join(_base, 'icon.ico')
            if os.path.isfile(_ico):
                self.iconbitmap(_ico)
                self._icon_path = _ico
        except Exception:
            logger.debug("Failed to set window icon", exc_info=True)

        # Compute DPI scale factor relative to the standard 96 DPI baseline.
        # On a 150% scaled Windows display this yields 1.5, on macOS Retina
        # typically 2.0 (but tkinter already handles Retina), on standard
        # displays 1.0.  Used to scale hardcoded pixel values (geometry,
        # column widths) so the app looks correct at any system scaling.
        self._dpi_scale: float = self.winfo_fpixels("1i") / 96.0
        # Clamp to reasonable range to avoid pathological values.
        # Never shrink below the 96-DPI design baseline: Aqua Tk reports
        # ~72 px/inch (points), which would otherwise scale the whole UI
        # down ~25% on every macOS launch.
        if self._dpi_scale < 1.0:
            self._dpi_scale = 1.0
        elif self._dpi_scale > 4.0:
            self._dpi_scale = 4.0

        def _s(px: int) -> int:
            """Scale a pixel value by the DPI factor."""
            return round(px * self._dpi_scale)

        self._s = _s
        # Clamp to the usable screen: on 1366x768 laptops (or 150% scaling on
        # 1920x1080) the scaled 1260x860 design size would exceed the display,
        # and a minsize larger than the screen makes the window unfittable.
        screen_w = self.winfo_screenwidth()
        screen_h = self.winfo_screenheight()
        win_w = min(_s(1260), screen_w - _s(40))
        win_h = min(_s(860), screen_h - _s(80))
        self.geometry(f"{win_w}x{win_h}")
        self.minsize(min(_s(1100), win_w), min(_s(640), win_h))

        # Apply modern flat theme before building any widgets
        try:
            install_modern_theme(dpi_scale=self._dpi_scale)
        except Exception:
            logger.debug("Modern theme failed, using default", exc_info=True)

        # Set base window background to match theme
        self.configure(background=C.BG_PRIMARY)

        # Copy the defaults table so a fresh install's config never aliases
        # the class attribute (its lists would be shared and mutable).
        self.config_data = load_config()

        self._folder_scan_thread: Optional[threading.Thread] = None
        self.event_queue: "queue.Queue[Tuple[str, dict]]" = queue.Queue()
        # The queue and the run lifecycle live in core; the session forwards
        # every worker event onto the queue above, and properties expose the
        # pieces under the names the rest of this class reads.
        self._queue = FileQueue()
        self._session = TranscriptionSession(
            self._queue,
            lambda kind, payload: self.event_queue.put((kind, payload)))

        # Live recording state
        self._recorder = None  # LiveRecorder instance (created on first use)
        # The "Identify speakers" preference, held while dictation clears the
        # checkbox. None whenever the microphone is not live.
        self._diarize_before_recording: Optional[bool] = None
        self._recording_locked: bool = False

        # Chips, by key: the token a menu opens under, and the label inside
        # it that carries the value. Both surfaces that build chips register
        # here, so neither depends on the other having been built first.
        self._chip_widgets: Dict[str, tk.Frame] = {}
        # The three pieces each chip is drawn from, so a run can show them
        # all as fixed rather than only the words.
        self._chip_parts: Dict[str, tuple] = {}
        self._chip_menu = None

        self.model_map: Dict[str, str] = {}
        # Language affinity per offered label, recorded from each model's
        # identity when the list is built — labels are never parsed for it.
        self.model_langs: Dict[str, Optional[str]] = {}
        # Where each offered label's model comes from, "local" or "hub",
        # recorded the same way and for the same reason.
        self.model_sources: Dict[str, str] = {}
        # Files the duration probe could not read at all.
        self.file_unreadable: set = set()
        self.file_items: Dict[str, str] = {}
        self.file_errors: Dict[str, str] = {}  # path -> error message for failed files
        # path -> the transcripts the run wrote for it, in the order they
        # were written; what the row's "Show in folder" reveals.
        self.file_outputs: Dict[str, List[str]] = {}
        self.file_durations: Dict[str, Optional[float]] = {}  # path -> audio seconds
        self._file_wall_starts: Dict[str, float] = {}  # path -> wall-clock start of transcription
        # Paused seconds already accumulated when each file started, so a pause
        # is subtracted from the files it actually spanned. See _paused_now.
        self._file_paused_starts: Dict[str, float] = {}
        self._job_wall_start: float = 0.0  # wall-clock start of current job
        self._no_files_notice_pending = False  # see _notify_no_files
        self._run_locked = False  # see _run_active / _set_run_locked

        self.backend_var = tk.StringVar(value="")
        self.model_var = tk.StringVar(value="")
        self.output_dir_var = tk.StringVar(value=self.config_data.get("last_output_dir", ""))
        _saved_lang = self.config_data.get("last_language", "he")
        if _saved_lang not in LANGUAGE_OPTIONS:
            _saved_lang = "he"
        self.language_var = tk.StringVar(value=_saved_lang)
        # The same language by its display name. One route sets the language
        # — the plan card's chip — and it goes through here, so the name and
        # the code cannot drift apart.
        self._lang_display_var = tk.StringVar(
            value=LANGUAGE_DISPLAY.get(_saved_lang, _saved_lang))
        self.task_var = tk.StringVar(value=self.config_data.get("last_task", "transcribe"))
        self.device_var = tk.StringVar(value=self.config_data.get("last_device", "auto"))
        self.compute_type_var = tk.StringVar(value=self.config_data.get("last_compute_type", "auto"))
        self.beam_size_var = tk.StringVar(value=str(self.config_data.get("last_beam_size", 5)))
        self.vad_var = tk.BooleanVar(value=self.config_data.get("last_vad_filter", True))
        self.condition_on_previous_text_var = tk.BooleanVar(
            value=self.config_data.get("last_condition_on_previous_text", True))
        self.batch_size_var = tk.StringVar(
            value=str(self.config_data.get("last_batch_size", 0)))
        self.speed_preset_var = tk.StringVar(
            value=self.config_data.get("last_speed_preset", "quality"))
        self.show_all_models_var = tk.BooleanVar(value=False)

        # Speaker diarization controls. The checkbox state is forced off when
        # the engine is absent so readiness can never block Start over an
        # invisible control. num_speakers is a StringVar (like beam/batch) so
        # mid-edit garbage can't raise inside Tk callbacks.
        self.diarize_var = tk.BooleanVar(value=self._diarize_enabled_initial(
            self.config_data.get("last_diarize", False), _HAS_PYANNOTE))
        self.num_speakers_var = tk.StringVar(
            value=self._speakers_within_menu(
                self.config_data.get("last_num_speakers", 0)))
        _saved_ddev = self.config_data.get("diarize_device", "auto")
        if _saved_ddev not in ("auto", "cpu"):
            _saved_ddev = "auto"
        self.diarize_device_var = tk.StringVar(value=_saved_ddev)

        self.job_status_var = tk.StringVar(value="Ready.")
        self.current_file_var = tk.StringVar(value="No file running")
        self.current_phase_var = tk.StringVar(value="Idle")  # internal state, no visible label
        self.overall_summary_var = tk.StringVar(value="0 files queued")

        # Internal state for compose functions (no visible labels)
        self._current_lang: str = ""
        self._last_file_speed: Optional[float] = None
        self._last_file_eta: Optional[str] = None
        # Whether this run identifies speakers, fixed at Start.
        self._run_diarize: bool = False
        # The same estimate in seconds: the run card says it in words.
        self._last_file_eta_s: Optional[float] = None
        self._last_file_elapsed_s: float = 0.0
        self._last_job_wall: float = 0.0
        self._last_finished_file_path: Optional[str] = None
        # The smoothed time-left figure the card displays (ui/eta.py); the
        # phase group tells it when one pass hands over to the next.
        # decay: this one is a countdown — the published figure ages
        # with the clock between engine estimates, so the display
        # ticks instead of holding whatever the engine holds.
        self._eta_smoother = EtaSmoother(decay=True)
        # The "transcribes an hour in about…" figure, held until it has
        # settled and stepped with the same hysteresis as the time left —
        # a sentence with fact grammar must not jitter like a ticker.
        self._hour_takes_smoother = EtaSmoother()
        # And its sibling for the whole pipeline with speakers on.
        self._hour_all_smoother = EtaSmoother()
        # Audio seconds per working wall second, per pass, as measured on
        # earlier runs and kept in the config: what lets the card promise
        # the whole file before the engine has measured anything.
        self._cal_rates: dict = dict(
            self.config_data.get("measured_rates") or {})
        self._eta_phase_group: Optional[str] = None
        # The engine's phase code as last posted, for every surface that
        # follows the phase: banner, running row, time-left wording.
        self._current_phase_code: str = ""
        # Set the moment Pause or Cancel is clicked; the card carries the
        # acknowledgment until the engine reports.
        self._ack_pending: Optional[str] = None
        # Wall seconds of each pass this run, pauses excluded: finished
        # files accumulated, plus the running file's latest report. What
        # keeps the speaker pass out of every figure labelled "transcribes".
        self._transcribe_wall_done: float = 0.0
        self._transcribe_wall_current: float = 0.0
        self._diarize_wall_done: float = 0.0
        self._diarize_wall_current: float = 0.0
        # Transcript text on its way to the pane, in word-sized chunks,
        # and the fractional insert credit carried between ticks.
        self._reveal_queue: deque = deque()
        self._reveal_after_id: Optional[str] = None
        self._reveal_credit: float = 0.0
        self._last_step_note: str = ""

        self.format_vars = {fmt: tk.BooleanVar(value=fmt in self.config_data.get("last_formats", ["txt", "srt"])) for fmt in OUTPUT_FORMATS}
        self.prevent_sleep_var = tk.BooleanVar(value=self.config_data.get("prevent_sleep", True))
        self.overwrite_outputs_var = tk.BooleanVar(
            value=self.config_data.get("overwrite_outputs", False))
        self._experimental_recording_var = tk.BooleanVar(
            value=self.config_data.get("experimental_recording", False))
        self._sleep_inhibitor = SleepInhibitor()
        self.readiness_var = tk.StringVar(value="")

        # Batch-level ETA tracking
        self._batch_audio_done: float = 0.0    # cumulative audio seconds completed
        # Audio seconds transcribed of the file in hand; folded into the
        # figure above when the file finishes.
        self._batch_audio_done_current: float = 0.0
        self._batch_wall_start: float = 0.0    # wall-clock start of batch

        # Session-level accumulators (across multiple runs)
        self._session_audio_total: float = 0.0
        self._session_wall_total: float = 0.0
        self._session_done_count: int = 0
        self._session_failed_count: int = 0
        self._session_run_count: int = 0

        # Elapsed ticker (1-second independent refresh)
        self._elapsed_ticker_id: Optional[str] = None
        # Liveness: when the engine last reported progress, and the
        # breathing ticker that watches the gap.
        self._last_progress_mono: float = 0.0
        self._liveness_id: Optional[str] = None
        self._liveness_soft: bool = False
        self._stall_cycles: int = 0
        self._stall_escalated: bool = False
        self._vram_ticker_id: Optional[str] = None
        self._current_file_path: Optional[str] = None  # path of file being transcribed

        # Live segment & word counters (internal, shown in tooltip)
        self._segments_done: int = 0
        self._words_transcribed: int = 0

        # Live preview paragraph state: whether the pane holds transcript text
        # yet (anything else in it is a status line), and whether the current
        # paragraph carries a speaker label. Together they decide where a blank
        # line separating two turns belongs.
        self._preview_has_content: bool = False
        self._preview_labeled: bool = False
        # path -> the transcript's lines as they were rendered, so a
        # finished row can open its own text.
        self.file_previews: Dict[str, List[tuple]] = {}
        # path -> the distinct speaker labels this file's run produced, which
        # is what the text panel counts. The setting is a hint; this is what
        # actually came back.
        self.file_speakers: Dict[str, set] = {}
        # The file the text panel is showing, when it is showing one file's
        # finished transcript rather than the run's live stream.
        self._reading_path: Optional[str] = None
        # What the last run produced, in the words above the panel. Kept so
        # the line can be put back: dictation writes its own line there, and
        # the result card it covers is still the panel's lead when the
        # dictation pane is done with.
        self._outcome_subtitle: str = ""
        # Whether the run is holding. The row of the file in hand reads it,
        # so it lives beside the other display-only states rather than in
        # the queue, which goes on holding that file as running.
        self._run_paused: bool = False
        # The colour the splitter pill carries, held so a hover can put it
        # back rather than reverting to the resting grey mid-run.
        self._sash_colour: str = C.SASH_GRIP

        # The dictation text as last written to disk; "" until a save.
        self._rec_saved_text: str = ""

        # GPU / device info
        self.device_info_var = tk.StringVar(value="")

        # What the run has got through, for the lines that state it.
        self._run_files_done: int = 0
        self._run_files_failed: int = 0
        self._run_files_total: int = 0

        self._build_ui()
        self._apply_speed_preset()  # set initial preset description
        self._populate_backends()
        # Build the model list AND restore the saved per-language model. Calling
        # _on_language_changed (rather than bare refresh_models) applies the
        # saved-pref > recommended > affinity ladder at startup, so a returning
        # user's last model choice is honoured instead of silently reset to the
        # first-sorted entry.
        self._on_language_changed()
        self._wire_readiness_checks()
        self._check_readiness()
        self._event_poll_id = self.after(120, self.process_event_queue)

        # Taskbar progress (Windows only, degrades silently)
        self._taskbar = TaskbarProgress()
        self.after(500, lambda: self._taskbar.bind(self))

        # Detect GPU/device at startup, off the main thread: the first read
        # imports torch, which takes seconds the window would spend still.
        self.after(600, self._start_device_detection)

        # Keyboard shortcuts
        self.bind_all("<Control-Return>", self._on_ctrl_enter)
        self.bind_all("<Escape>", self._on_escape)

        # Exit confirmation when job is running
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        if sys.platform == "darwin":
            # Cmd+Q / app-menu Quit terminates Tk directly without firing
            # WM_DELETE_WINDOW — route it through the same close path so the
            # running-job confirm, config save, and caffeinate release happen.
            try:
                self.createcommand("::tk::mac::Quit", self._on_close)
            except Exception:
                logger.debug("Could not register mac Quit handler", exc_info=True)

        # Auto-refresh model list when window regains focus (debounced)
        self._last_focus_refresh: float = 0.0
        self.bind("<FocusIn>", self._on_focus_in)

        self._reveal()

    def _reveal(self) -> None:
        """Put the built window on screen.

        Called last, once every control has its value: showing the window
        earlier would only map it, because nothing between here and the main
        loop draws, leaving a blank frame on screen instead of a hidden one.
        Aqua does not always hand a window raised from withdrawn the focus,
        which is why the app asks for it: this runs once, at launch, when
        being the front window is what the user just asked for.
        """
        self.deiconify()
        self.lift()
        if sys.platform == "darwin":
            try:
                self.focus_force()
            except tk.TclError:
                logger.debug("Could not focus the window on reveal", exc_info=True)

    # --- Font constants for typographic hierarchy ---
    FONT_SECTION = (SYSTEM_FONT, _fs(13), "bold")
    FONT_LABEL = (SYSTEM_FONT, _fs(10))
    FONT_LABEL_BOLD = (SYSTEM_FONT, _fs(10), "bold")
    FONT_VALUE = (SYSTEM_FONT, _fs(10))
    FONT_SMALL = (SYSTEM_FONT, _fs(9))
    FONT_BUTTON = (SYSTEM_FONT, _fs(10))
    FONT_START = (SYSTEM_FONT, _fs(11), "bold")
    # The sentence a card exists for: the result's headline.
    FONT_HEADLINE = (SYSTEM_FONT, _fs(11), "bold")
    FONT_SENTENCE = (SYSTEM_FONT, _fs(11))
    FONT_SENTENCE_CHIP = (SYSTEM_FONT, _fs(11), "bold")

    # --- Color system: semantic palette from Colors class ---
    CLR_IDLE_BG = C.STATUS_IDLE_BG
    CLR_IDLE_FG = C.STATUS_IDLE_FG
    CLR_RUNNING_BG = C.STATUS_RUNNING_BG
    CLR_RUNNING_FG = C.STATUS_RUNNING_FG
    CLR_RUNNING_ACCENT = C.ACCENT
    CLR_PAUSED_BG = C.STATUS_PAUSED_BG
    CLR_PAUSED_FG = C.STATUS_PAUSED_FG
    CLR_SUCCESS_BG = C.STATUS_SUCCESS_BG
    CLR_SUCCESS_FG = C.STATUS_SUCCESS_FG
    CLR_ERROR_BG = C.STATUS_ERROR_BG
    CLR_ERROR_FG = C.STATUS_ERROR_FG
    CLR_WARNING_FG = C.STATUS_WARNING_FG

    # --- Global exception handling ---
    _crash_dialog_shown = False

    def report_callback_exception(self, exc_type, exc_value, exc_tb):
        """Override Tk's default handler to log + show a crash dialog."""
        import traceback as _tb
        logger.critical(
            "Unhandled exception in UI callback:\n%s",
            "".join(_tb.format_exception(exc_type, exc_value, exc_tb)),
        )
        self._show_crash_dialog(exc_type, exc_value, exc_tb)

    def _show_crash_dialog(self, exc_type, exc_value, exc_tb) -> None:
        """Show a modal dialog with the traceback and action buttons."""
        import traceback as _tb
        if self._crash_dialog_shown:
            return  # prevent recursive crash dialogs
        self._crash_dialog_shown = True
        try:
            tb_text = "".join(_tb.format_exception(exc_type, exc_value, exc_tb))
            dlg = tk.Toplevel(self)
            dlg.withdraw()
            dlg.title(f"{APP_TITLE} \u2014 Unexpected Error")
            dlg.resizable(True, True)
            dlg.transient(self)
            if self._icon_path:
                dlg.iconbitmap(self._icon_path)

            _s = self._s
            frame = ttk.Frame(dlg, padding=_s(20))
            frame.pack(fill="both", expand=True)

            ttk.Label(
                frame, text="Something went wrong.",
                font=(SYSTEM_FONT, _fs(13), "bold"),
            ).pack(anchor="w")
            ttk.Label(
                frame,
                text="The error has been logged. You can copy the details below.",
                font=self.FONT_SMALL, foreground=C.TEXT_TERTIARY,
            ).pack(anchor="w", pady=(_s(4), _s(12)))

            # Scrollable traceback
            text_frame = ttk.Frame(frame)
            text_frame.pack(fill="both", expand=True)
            scrollbar = ttk.Scrollbar(text_frame, orient="vertical")
            scrollbar.pack(side="right", fill="y")
            text_widget = tk.Text(
                text_frame, wrap="word", font=("Consolas" if sys.platform == "win32" else "Menlo", 9),
                bg=C.TOOLTIP_BG, fg=C.TOOLTIP_FG, insertbackground=C.TOOLTIP_FG,
                relief="flat", borderwidth=0,
                yscrollcommand=scrollbar.set,
                height=16, width=80,
            )
            text_widget.pack(fill="both", expand=True)
            scrollbar.config(command=text_widget.yview)
            text_widget.insert("1.0", tb_text)
            text_widget.config(state="disabled")

            # Action buttons
            btn_frame = ttk.Frame(frame)
            btn_frame.pack(fill="x", pady=(_s(12), 0))

            def _copy():
                self.clipboard_clear()
                self.clipboard_append(tb_text)

            def _open_logs():
                try:
                    _open_path(get_log_dir())
                except Exception:
                    pass

            copy_btn = self._make_button(btn_frame, text="Copy to clipboard", command=_copy)
            copy_btn.pack(side="left", padx=(0, _s(8)))
            log_btn = self._make_button(btn_frame, text="Open log folder", command=_open_logs)
            log_btn.pack(side="left")
            close_btn = self._make_button(btn_frame, text="Close", command=dlg.destroy)
            close_btn.pack(side="right")

            def _on_dismiss():
                self._crash_dialog_shown = False
                dlg.destroy()

            # Route every dismissal path (Escape, window close, Close button)
            # through _on_dismiss so the guard flag is always reset — otherwise
            # dismissing with Escape suppresses all later crash dialogs.
            self._bind_dialog_dismiss(dlg, _on_dismiss)
            close_btn.config(command=_on_dismiss)

            self._center_dialog(dlg)
            dlg.grab_set()
        except Exception:
            # If the crash dialog itself crashes, reset the flag and log
            self._crash_dialog_shown = False
            logger.critical("Failed to show crash dialog", exc_info=True)

    # --- Button style definitions ---
    _BTN_STYLES = {
        "primary": {
            "bg": C.ACCENT, "fg": "white",
            "hover_bg": C.ACCENT_HOVER, "press_bg": C.ACCENT_PRESS,
            "disabled_bg": C.BTN_PRIMARY_DISABLED_BG, "disabled_fg": C.BTN_PRIMARY_DISABLED_FG,
        },
        "secondary": {
            "bg": C.BTN_SECONDARY_BG, "fg": C.TEXT_PRIMARY,
            "hover_bg": C.BTN_SECONDARY_HOVER, "press_bg": C.BTN_SECONDARY_PRESS,
            "disabled_bg": C.BTN_DISABLED_BG, "disabled_fg": C.BTN_DISABLED_FG,
        },
        # The same chip silhouette as secondary — red text alone on the
        # footer strip read as a link, not a control.
        "destructive": {
            "bg": C.BTN_SECONDARY_BG, "fg": C.BTN_DESTRUCTIVE_FG,
            "hover_bg": C.BTN_DESTRUCTIVE_HOVER, "press_bg": C.BTN_DESTRUCTIVE_PRESS,
            "disabled_bg": C.BTN_DISABLED_BG, "disabled_fg": C.BTN_DISABLED_FG,
        },
    }

    def _make_button(self, parent: tk.Widget, text: str,
                     command=None, variant: str = "secondary",
                     font=None, icon_name: str = "", **kwargs) -> tk.Button:
        """Create a styled button with hover feedback, optionally with an icon.

        Variants: 'primary' (filled accent), 'secondary' (neutral),
        'destructive' (red text).

        If icon_name is provided and the corresponding PNG exists, the button
        shows icon + text (compound="left"). If the icon is missing, falls
        back to text-only.
        """
        colors = self._BTN_STYLES.get(variant, self._BTN_STYLES["secondary"])
        defaults = dict(
            background=colors["bg"], foreground=colors["fg"],
            activebackground=colors["press_bg"],
            activeforeground=colors["fg"],
            disabledforeground=colors["disabled_fg"],
            font=font or self.FONT_BUTTON,
            relief="flat", borderwidth=0,
            padx=12, pady=5, cursor="hand2",
            # Every button is reachable by Tab and pressed by Space. Without
            # it there is no keyboard route to adding a file, removing one,
            # pausing a run, or closing the settings window.
            takefocus=1,
            highlightthickness=1, highlightbackground=C.BG_PRIMARY,
            highlightcolor=C.ACCENT,
        )
        defaults.update(kwargs)
        btn = tk.Button(parent, text=text, command=command, **defaults)
        btn._btn_colors = colors  # type: ignore[attr-defined]
        btn._btn_variant = variant  # type: ignore[attr-defined]

        # The icon's name is kept on the button, because which rendering of
        # it the button wears follows the variant, and the variant can change
        # after this call.
        if icon_name:
            btn._icon_name = icon_name  # type: ignore[attr-defined]
            if self._apply_button_icon(btn, variant) and text:
                btn.configure(padx=8)  # tighter padding with icon

        # The colours are read off the button, not off the table this call
        # picked: a button whose variant changes later must hover and settle
        # in the colours it carries now.
        def on_enter(e):
            if str(btn.cget("state")) != "disabled":
                btn.configure(background=btn._btn_colors["hover_bg"])

        def on_leave(e):
            if str(btn.cget("state")) != "disabled":
                btn.configure(background=btn._btn_colors["bg"])

        btn.bind("<Enter>", on_enter)
        btn.bind("<Leave>", on_leave)

        return btn

    def _apply_button_icon(self, btn: tk.Button, variant: str) -> bool:
        """Give a button the rendering of its icon that *variant* needs.

        A filled button carries white text, so it takes the white rendering
        of its icon; every other variant takes the dark one. Where a variant
        has no rendering the button shows its text alone — the dark glyph on
        the accent is the thing this avoids, so it is never the fallback.

        Returns whether an icon is now on the button. A button built without
        one is left alone.
        """
        name = getattr(btn, "_icon_name", "")
        if not name:
            return False
        img = None
        if variant == "primary":
            img = load_icon(f"{name}-white", self._dpi_scale)
        else:
            img = load_icon(name, self._dpi_scale)
        if img is None:
            btn.configure(image="", compound="none")
            btn._icon_ref = None  # type: ignore[attr-defined]
            return False
        btn.configure(image=img,
                      compound="left" if btn.cget("text") else "center")
        # Tk collects an image nothing else refers to, and the button goes
        # blank; the reference lives on the button that shows it.
        btn._icon_ref = img  # type: ignore[attr-defined]
        return True

    def _set_button_variant(self, btn: tk.Button, variant: str) -> None:
        """Restyle a button as *variant*, keeping whether it is enabled.

        The colours a button answers to are recorded on it at build time, so
        a variant change replaces that record as well — the next enable
        reads it, and paints the variant the button now carries. The icon
        follows, because the ink that reads on one variant disappears into
        another.
        """
        colors = self._BTN_STYLES.get(variant, self._BTN_STYLES["secondary"])
        if getattr(btn, "_btn_colors", None) is colors:
            return
        btn._btn_colors = colors  # type: ignore[attr-defined]
        btn._btn_variant = variant  # type: ignore[attr-defined]
        enabled = str(btn.cget("state")) != "disabled"
        btn.configure(activebackground=colors["press_bg"],
                      activeforeground=colors["fg"],
                      disabledforeground=colors["disabled_fg"])
        self._apply_button_icon(btn, variant)
        self._set_button_enabled(btn, enabled)

    def _set_button_enabled(self, btn: tk.Button, enabled: bool) -> None:
        """Enable/disable a styled button, updating colors to match.

        The icon swaps with the state: Tk dithers a disabled button's
        image into a checkerboard, so the disabled state carries its own
        faded rendering instead.
        """
        colors = getattr(btn, "_btn_colors", self._BTN_STYLES["secondary"])
        if enabled:
            btn.configure(state="normal", background=colors["bg"],
                         foreground=colors["fg"])
            if getattr(btn, "_icon_name", ""):
                self._apply_button_icon(
                    btn, getattr(btn, "_btn_variant", "secondary"))
        else:
            btn.configure(state="disabled", background=colors["disabled_bg"],
                         foreground=colors["disabled_fg"])
            if getattr(btn, "_icon_name", ""):
                faded = load_icon_faded(btn._icon_name, self._dpi_scale,
                                        colors["disabled_bg"])
                if faded is not None:
                    btn.configure(image=faded)
                    btn._icon_ref = faded  # type: ignore[attr-defined]

    def _foot_link(self, parent, text: str, command, side: str) -> tk.Label:
        """One of the two quiet links along the foot of the window."""
        link = ttk.Label(parent, text=text, font=self.FONT_SMALL,
                         foreground=C.TEXT_TERTIARY, cursor="hand2")
        link.pack(side=side)
        link.bind("<Button-1>", lambda _e: command())
        link.bind("<Enter>",
                  lambda _e: link.configure(foreground=C.ACCENT))
        link.bind("<Leave>",
                  lambda _e: link.configure(foreground=C.TEXT_TERTIARY))
        return link

    def _build_ui(self) -> None:
        # === THE FOOT: every setting on the left, what this is on the right
        from hebrewscribe import __version__
        foot = ttk.Frame(self, padding=(16, 7, 16, 9))
        foot.pack(side="bottom", fill="x")
        self._all_settings_link = self._foot_link(
            foot, "All settings", self._open_advanced_dialog, "left")
        self._version_link = self._foot_link(
            foot, f"{APP_TITLE} {__version__}", self._show_about_dialog,
            "right")

        # === MAIN CONTENT ===
        self._root_frame = ttk.Frame(self, padding=(16, 12, 16, 0))
        self._root_frame.pack(fill="both", expand=True)
        root = self._root_frame

        # --- Header: banner only (state indicator, shown during transcription) ---
        self._header_frame = ttk.Frame(root)
        self._header_frame.pack(fill="x")

        # --- Settings dialog (hidden at startup) ---
        self._build_advanced_dialog()

        # --- State banner: colored strip below settings, changes with app state ---
        self._banner_frame = tk.Frame(self._header_frame,
                                      background=C.BG_PRIMARY, height=0)
        # Centred, and one line tall whether or not it carries a word: the
        # strip appears and goes as the run starts and ends, and a label that
        # collapsed when empty moved the whole window with it.
        self._banner_label = tk.Label(
            self._banner_frame, text="", font=self.FONT_VALUE,
            background=C.BG_PRIMARY, foreground=self.CLR_IDLE_FG,
            anchor="center", height=1, padx=12, pady=4,
        )
        self._banner_label.pack(fill="x")
        # Packed here and never unpacked, carrying the window's own colour
        # until it has a state to name: the strip's height is reserved from
        # launch, so a run beginning does not push the panes down a row.
        self._banner_frame.pack(fill="x", pady=(4, 0))

        # --- Middle: file queue + run details ---
        self._paned = ttk.Panedwindow(root, orient="horizontal")
        self._paned.pack(fill="both", expand=True, pady=(6, 0))
        middle = self._paned
        # Apply the 60/40 split once real geometry exists — without this the
        # sash sat wherever clam left it (~80/20). Once. Nothing moves it
        # afterwards except the user, so a split they chose is the one they
        # keep, and dictation, which puts it back.
        self._panel_ratio_initialized = False
        self._paned.bind("<Configure>", self._init_panel_ratio_once, add="+")

        # Gutter padding: breathing room between panel content and the sash.
        # Right panel gets more (12px) because its heading text is flush against
        # the sash edge; left panel gets less (8px) because the queue's rows end
        # in whitespace rather than at a hard edge.
        left = ttk.Frame(middle, padding=(0, 0, self._s(8), 0))
        right = ttk.Frame(middle, padding=(self._s(12), 0, 0, 0))
        middle.add(left, weight=3)   # idle default 60/40
        middle.add(right, weight=2)
        self._build_sash_grip()

        # === LEFT: Audio queue ===
        ttk.Label(left, text="Audio queue", font=self.FONT_SECTION).pack(anchor="w")
        self._queue_subtitle = ttk.Label(
            left, text=presenter.queue_subtitle(),
            font=self.FONT_SMALL, foreground=C.TEXT_TERTIARY)
        self._queue_subtitle.pack(anchor="w", pady=(0, 8))
        # No extra padding: toolbar and tree share the heading's left edge
        # (one content margin everywhere).
        files_frame = ttk.Frame(left)
        files_frame.pack(fill="both", expand=True)

        toolbar = ttk.Frame(files_frame)
        toolbar.pack(fill="x", pady=(0, 10))
        self._btn_add_files = self._make_button(toolbar, text="Add files", command=self.add_files, icon_name="add-file")
        self._btn_add_files.pack(side="left")
        self._btn_add_folder = self._make_button(toolbar, text="Add folder", command=self.add_folder, icon_name="add-folder")
        self._btn_add_folder.pack(side="left", padx=(PAD_TOOLBAR_GAP, 0))
        self._btn_remove = self._make_button(toolbar, text="Remove", command=self.remove_selected_files, icon_name="remove")
        self._btn_remove.pack(side="left", padx=(PAD_TOOLBAR_GAP, 0))
        self._btn_clear = self._make_button(toolbar, text="Clear session", command=self.clear_files, icon_name="clear")
        self._btn_clear.pack(side="left", padx=(PAD_TOOLBAR_GAP, 0))
        # Remove/Clear start disabled (no files, no selection)
        self._set_button_enabled(self._btn_remove, False)
        self._set_button_enabled(self._btn_clear, False)

        # Record — dictation straight into the app, at the end of the row
        # and only while the setting that offers it is on.
        if _HAS_SOUNDDEVICE:
            self.record_button = self._make_button(
                toolbar, text="Record", command=self._toggle_recording)
            if self._experimental_recording_var.get():
                self.record_button.pack(side="left",
                                        padx=(PAD_TOOLBAR_GAP, 0))
        else:
            self.record_button = None

        tree_container = ttk.Frame(files_frame)
        tree_container.pack(fill="both", expand=True)

        self.file_tree = ttk.Treeview(
            tree_container,
            columns=QUEUE_VALUE_COLUMNS,
            show="tree headings",
            selectmode="extended",
            height=16,
        )
        tree_vsb = ttk.Scrollbar(tree_container, orient="vertical", command=self.file_tree.yview)
        tree_hsb = ttk.Scrollbar(tree_container, orient="horizontal", command=self.file_tree.xview)
        # Held so the pair can be re-decided together, from anything that
        # changes the queue or the room it has.
        self._queue_hsb = tree_hsb
        self._queue_vsb = tree_vsb

        # Both bars auto-hide: a permanent thumb spanning its whole trough is
        # dead chrome. Each answers to hidden pixels rather than to the
        # fractions alone, so a view that clears the edge by a hair keeps
        # its bar away.
        def _on_tree_xscroll(first, last):
            sync_queue_scrollbar(tree_hsb, first, last,
                                 self.file_tree.winfo_width(),
                                 has_rows=bool(self.file_paths))
        self.file_tree.configure(xscrollcommand=_on_tree_xscroll)

        # Headings anchored to match their cells; fixed-vocabulary columns
        # sized to content with stretch=False so shrinkage never shears
        # "Transcribing" into "Transcribin(" — File is the sole stretch column.
        self.file_tree.heading("#0", text="File", anchor="w")
        self.file_tree.heading("length", text="Length", anchor="e")
        self.file_tree.heading("status", text="Status", anchor="w")
        self.file_tree.heading("transcript", text="Transcript", anchor="w")
        _s = self._s

        def _column(key, **kwargs):
            width, minwidth = QUEUE_COLUMNS[key]
            self.file_tree.column(key, width=_s(width), minwidth=_s(minwidth), **kwargs)

        _column("#0", anchor="w", stretch=True)
        _column("length", anchor="e", stretch=False)
        _column("status", anchor="w", stretch=False)
        _column("transcript", anchor="w", stretch=False)

        # State colors + alternating row backgrounds
        # A waiting row's data is data: full ink, with the Status
        # word carrying the state. The muted grey stays for rows a
        # run has set aside (cancelled).
        self.file_tree.tag_configure("queued",
                                     foreground=C.TEXT_PRIMARY)
        # The active row's tint is the strongest in the queue: the eye
        # finds the work before it finds anything merely being read.
        self.file_tree.tag_configure("running", foreground=self.CLR_RUNNING_FG,
                                     background=C.STATUS_RUNNING_BG)
        self.file_tree.tag_configure("done", foreground=self.CLR_SUCCESS_FG)
        self.file_tree.tag_configure("failed", foreground=self.CLR_ERROR_FG)
        self.file_tree.tag_configure("cancelled", foreground=self.CLR_IDLE_FG)
        self.file_tree.tag_configure("unreadable", foreground=self.CLR_WARNING_FG)
        # The file a pause holds, in the amber the rest of the paused state
        # already uses.
        self.file_tree.tag_configure("paused",
                                     foreground=self.CLR_PAUSED_FG,
                                     background=C.STATUS_PAUSED_ROW_BG)
        # The row whose transcript is open keeps its green Done word --
        # finishing is the fact -- and a quiet tint says the pane is
        # showing it.
        self.file_tree.tag_configure("reading",
                                     foreground=self.CLR_SUCCESS_FG,
                                     background=C.STATUS_READING_BG)
        self.file_tree.tag_configure("stripe", background=C.BG_STRIPE)

        self.file_tree.grid(row=0, column=1, sticky="nsew")
        tree_vsb.grid(row=0, column=2, sticky="ns")
        tree_hsb.grid(row=1, column=1, sticky="ew")
        # Both hidden until content actually overflows; the scroll commands
        # bring each back.
        tree_vsb.grid_remove()
        tree_hsb.grid_remove()
        tree_container.rowconfigure(0, weight=1)
        tree_container.columnconfigure(1, weight=1)

        def _on_tree_scroll(first, last):
            sync_queue_scrollbar(tree_vsb, first, last,
                                 self.file_tree.winfo_height(),
                                 has_rows=bool(self.file_paths))
        self.file_tree.configure(yscrollcommand=_on_tree_scroll)

        def _on_tree_resize(_e=None):
            self._reelide_tree_names()
            # The panel narrows when a run starts and widens when it ends;
            # neither moves the view, so neither fires a scroll command.
            self.sync_queue_bars()
        self.file_tree.bind("<Configure>", lambda e: self.after(50, _on_tree_resize))
        # Column drag-resizes don't fire <Configure>; catch the release.
        self.file_tree.bind("<ButtonRelease-1>",
                            lambda e: self.after(50, self._reelide_tree_names),
                            add="+")

        # The empty state sits on the list's own surface, so an empty queue
        # reads as an empty list rather than a hole where one will appear.
        self._empty_frame = tk.Frame(tree_container,
                                     background=C.BG_ELEVATED)
        empty_inner = tk.Frame(self._empty_frame, background=C.BG_ELEVATED)
        empty_inner.pack(expand=True)
        icon = load_icon("empty-queue", self._dpi_scale)
        if icon is not None:
            # No fallback glyph: a character borrowed as an icon renders
            # differently under Segoe UI and SF Pro, and nothing reads
            # better than a shape that changes between the two.
            self._empty_icon = tk.Label(empty_inner, image=icon,
                                        background=C.BG_ELEVATED)
            self._empty_icon._icon_ref = icon  # type: ignore[attr-defined]
            self._empty_icon.pack(pady=(0, self._s(9)))
        self._empty_headline = tk.Label(
            empty_inner, text="No audio files yet",
            font=(SYSTEM_FONT, _fs(12)), foreground=C.TEXT_EMPTY_STATE,
            background=C.BG_ELEVATED,
        )
        self._empty_headline.pack()
        # Both lines are settled once _setup_dnd reports whether dropping
        # actually works: promising a gesture that silently does nothing is
        # worse than silence, so the drop is named only where it exists.
        self._empty_dnd_hint = tk.Label(
            empty_inner, text="Add files or a folder with the buttons above",
            font=(SYSTEM_FONT, _fs(9)),
            foreground=C.TEXT_PLACEHOLDER, background=C.BG_ELEVATED,
        )
        self._empty_dnd_hint.pack(pady=(self._s(4), 0))

        self._setup_dnd(tree_container)
        if getattr(self, "_dnd_enabled", False):
            self._empty_headline.configure(
                text="Drop audio or video files here")
            self._empty_dnd_hint.configure(
                text="or add them with the buttons above")

        self._tree_menu = tk.Menu(self.file_tree, tearoff=0)
        self._tree_menu.add_command(label="Show error", command=self._show_file_error)
        self._tree_menu.add_command(label="Retry failed", command=self._retry_failed)
        self._tree_menu.add_separator()
        self._tree_menu.add_command(label="Copy path", command=self._copy_file_path)
        self._tree_menu.add_command(label="Remove selected", command=self.remove_selected_files)
        self._tree_menu.add_separator()
        self._tree_menu.add_command(label="Move to top", command=self._move_selection_top)
        self._tree_menu.add_command(label="Move up", command=self._move_selection_up)
        self._tree_menu.add_command(label="Move down", command=self._move_selection_down)
        self._tree_menu.add_command(label="Move to bottom", command=self._move_selection_bottom)
        self.file_tree.bind("<Button-3>", self._on_tree_right_click)
        if sys.platform == "darwin":
            # macOS Aqua delivers the secondary (right) click as Button-2, so the
            # queue context menu never opens on <Button-3> alone (matches the
            # Activity tree's darwin binding).
            self.file_tree.bind("<Button-2>", self._on_tree_right_click)
        self.file_tree.bind("<Double-1>", self._on_tree_double_click)
        # The Transcript column's offer is text, so the click is placed by
        # column rather than delivered by a widget the row cannot host.
        self.file_tree.bind("<Button-1>", self._on_tree_click, add="+")

        # Dragging a row to reorder it. The lifted row and the line that
        # shows where it lands are frames placed over the tree, so they
        # scroll with it; both are children of the tree for that reason.
        self._drag_path: Optional[str] = None
        self._drag_from: Optional[int] = None
        self._drag_start_y = 0
        self._drag_label = ""
        self._drag_target: Optional[int] = None
        self._drag_row = tk.Label(
            self.file_tree, text="", font=(SYSTEM_FONT, _fs(10)),
            background=C.BG_ELEVATED, foreground=self.CLR_RUNNING_ACCENT,
            highlightbackground=C.CHIP_UNDERLINE, highlightthickness=1,
            anchor="w", padx=self._s(10), pady=self._s(3))
        self._drag_line = tk.Frame(self.file_tree, background=C.ACCENT)
        self._build_row_images()
        self.file_tree.bind("<Button-1>", self._drag_press, add="+")
        self.file_tree.bind("<B1-Motion>", self._drag_motion, add="+")
        self.file_tree.bind("<ButtonRelease-1>", self._drag_release, add="+")

        # Keyboard shortcuts for reorder
        self.bind("<Alt-Home>", lambda e: self._move_selection_top())
        self.bind("<Alt-Up>", lambda e: self._move_selection_up())
        self.bind("<Alt-Down>", lambda e: self._move_selection_down())
        self.bind("<Alt-End>", lambda e: self._move_selection_bottom())

        # Selection change triggers button state update
        def _on_tree_select(e):
            self._update_move_button_state()
            self._update_queue_button_state()
        self.file_tree.bind("<<TreeviewSelect>>", _on_tree_select)

        # Flash tag for reorder feedback
        self.file_tree.tag_configure("flash", background=C.HIGHLIGHT_FLASH)

        # Row hover highlight, and the tip naming the hovered file's folder —
        # one tooltip over the whole list, re-aimed as the row under the
        # pointer changes.
        self._hover_row_id: Optional[str] = None
        self.file_tree.tag_configure("hover", background=C.HIGHLIGHT_HOVER)
        self._row_tip = ToolTip(self.file_tree, self._hovered_row_path)
        self.file_tree.bind("<Motion>", self._on_tree_hover)
        self.file_tree.bind("<Leave>", self._on_tree_leave)

        # === RIGHT: This run ===
        # The heading sits on the same left edge as the panels it names
        # (the details frame's own inset), not on the column's raw edge.
        ttk.Label(right, text="This run", font=self.FONT_SECTION).pack(
            anchor="w", padx=(10, 0))
        self._run_subtitle = ttk.Label(right, text="",
                  font=self.FONT_SMALL, foreground=C.TEXT_TERTIARY)
        self._run_subtitle.pack(anchor="w", pady=(0, 8), padx=(10, 0))
        # Left inset only: the boxes' right edge is the banner's.
        details_frame = ttk.Frame(right, padding=(10, 0, 0, 0))
        details_frame.pack(fill="both", expand=True)

        # --- Result card: what the run produced, once it is over ---
        # Built before the plan card so it packs above it: the outcome
        # first, then what a further Start would do.
        self._result_card_edge = tk.Frame(details_frame,
                                          background=self.CLR_SUCCESS_FG)
        # NOT packed — shown by _show_result_card()
        result_box = tk.Frame(self._result_card_edge, background=C.BG_CARD,
                              highlightbackground=C.BORDER_CARD,
                              highlightcolor=C.BORDER_CARD,
                              highlightthickness=1)
        result_box.pack(fill="both", padx=(_s(4), 0))
        result_inner = tk.Frame(result_box, background=C.BG_CARD,
                                padx=_s(14), pady=_s(12))
        result_inner.pack(fill="x")
        result_inner.grid_columnconfigure(0, weight=1)
        self._result_headline_var = tk.StringVar(value="")
        self._result_headline_label = tk.Label(
            result_inner, textvariable=self._result_headline_var,
            font=self.FONT_HEADLINE, background=C.BG_CARD,
            foreground=C.TEXT_PRIMARY, anchor="w", borderwidth=0, padx=0)
        self._result_headline_label.grid(row=0, column=0, sticky="w")
        self._result_detail_var = tk.StringVar(value="")
        # Wrapped: the receipt joined this line, and a label that cannot
        # wrap hands its tail to the button beside it.
        tk.Label(result_inner, textvariable=self._result_detail_var,
                 font=self.FONT_SMALL, background=C.BG_CARD,
                 foreground=C.TEXT_SECONDARY, anchor="w", justify="left",
                 wraplength=_s(270),
                 borderwidth=0, padx=0).grid(row=1, column=0, sticky="w",
                                             pady=(_s(2), 0))
        self._result_show_btn = self._make_button(
            result_inner, text="  Show in folder  ",
            command=self._show_run_outputs, variant="secondary")
        self._result_show_btn.grid(row=0, column=1, rowspan=2,
                                   sticky="e", padx=(_s(12), 0))

        # The amber strip: what did not work, beside the file it names.
        # The same amber the paused state uses.
        self._failure_strip_edge = tk.Frame(
            details_frame, background=C.STATUS_PAUSED_BORDER)
        # NOT packed — shown alongside the result card when a file failed
        strip = tk.Frame(self._failure_strip_edge,
                         background=C.STATUS_PAUSED_BG,
                         highlightbackground=C.STATUS_PAUSED_BORDER,
                         highlightthickness=1)
        strip.pack(fill="both", padx=(_s(4), 0))
        strip_inner = tk.Frame(strip, background=C.STATUS_PAUSED_BG,
                               padx=_s(12), pady=_s(7))
        strip_inner.pack(fill="x")
        self._failure_strip_var = tk.StringVar(value="")
        tk.Label(strip_inner, textvariable=self._failure_strip_var,
                 font=self.FONT_SMALL, background=C.STATUS_PAUSED_BG,
                 foreground=C.STATUS_PAUSED_FG, anchor="w",
                 borderwidth=0, padx=0).pack(side="left")
        self._retry_link = tk.Label(
            strip_inner, text="Try it again",
            font=(SYSTEM_FONT, _fs(9), "bold"),
            background=C.STATUS_PAUSED_BG, foreground=C.STATUS_PAUSED_FG,
            cursor="hand2", borderwidth=0, padx=0)
        self._retry_link.pack(side="right")
        self._retry_link.bind("<Button-1>", lambda _e: self._retry_failed())

        # The red strip: why a run stopped before it reached a file. The
        # amber strip names files, and a run that fails while loading or
        # downloading the model has none to name — so the reason has a
        # place of its own, and stays on screen to be read.
        self._run_error_edge = tk.Frame(details_frame,
                                        background=self.CLR_ERROR_FG)
        # NOT packed — shown by _show_run_error()
        error_box = tk.Frame(self._run_error_edge,
                             background=self.CLR_ERROR_BG,
                             highlightbackground=self.CLR_ERROR_FG,
                             highlightthickness=1)
        error_box.pack(fill="both", padx=(_s(4), 0))
        error_inner = tk.Frame(error_box, background=self.CLR_ERROR_BG,
                               padx=_s(12), pady=_s(7))
        error_inner.pack(fill="x")
        self._run_error_var = tk.StringVar(value="")
        tk.Label(error_inner, textvariable=self._run_error_var,
                 font=self.FONT_SMALL, background=self.CLR_ERROR_BG,
                 foreground=self.CLR_ERROR_FG, anchor="w", justify="left",
                 wraplength=_s(PANEL_TEXT_WRAP_PX),
                 borderwidth=0, padx=0).pack(fill="x")

        # --- Plan card: what a Start would do, stated before it is pressed ---
        self._plan_card = tk.Frame(details_frame, background=C.BG_PRIMARY)
        self._plan_card.pack(fill="x", pady=(0, _s(8)))
        plan_box = tk.Frame(self._plan_card, background=C.BG_CARD,
                            highlightbackground=C.BORDER_CARD,
                            highlightcolor=C.BORDER_CARD,
                            highlightthickness=1)
        # The 4px offset stands in for the rail the stateful cards carry,
        # so every box in the column shares one left edge.
        plan_box.pack(fill="x", padx=(_s(4), 0))
        plan_inner = tk.Frame(plan_box, background=C.BG_CARD,
                              padx=_s(14), pady=_s(12))
        plan_inner.pack(fill="x")
        plan_inner.grid_columnconfigure(1, weight=1)
        # Every value is a chip: the row states the setting and opens the
        # alternatives, and _refresh_plan_card restates a value through the
        # chip's own phrase label rather than a second record of it.
        rows = self._plan_row_values()
        for idx, (key, value) in enumerate(rows):
            tk.Label(plan_inner, text=key, font=self.FONT_SMALL,
                     background=C.BG_CARD, foreground=C.TEXT_TERTIARY,
                     anchor="w", borderwidth=0, padx=0,
                     ).grid(row=idx, column=0, sticky="w", pady=_s(3))
            chip = self._make_chip(plan_inner, PLAN_CHIPS[key], value,
                                   font=self.FONT_LABEL,
                                   background=C.BG_CARD)
            chip.grid(row=idx, column=1, sticky="w",
                      padx=(_s(16), 0), pady=_s(3))
        tk.Frame(plan_inner, height=1, background=C.BORDER_CARD).grid(
            row=len(rows), column=0, columnspan=2, sticky="ew",
            pady=(_s(11), _s(9)))
        # Wrapped: several problems can hold Start back at once, and the
        # line names every one of them.
        self._plan_readiness_label = tk.Label(
            plan_inner, text="", font=self.FONT_SMALL, background=C.BG_CARD,
            foreground=self.CLR_SUCCESS_FG, anchor="w", justify="left",
            wraplength=_s(PANEL_TEXT_WRAP_PX), borderwidth=0, padx=0)
        self._plan_readiness_label.grid(row=len(rows) + 1, column=0,
                                        columnspan=2, sticky="w")
        # Start sits in the footer of the plan it starts, full width.
        self.start_button = self._make_button(
            plan_inner, text="  Start transcription  ",
            command=self.start_transcription, variant="primary",
            font=self.FONT_START, pady=10, padx=20,
        )
        self.start_button.grid(row=len(rows) + 2, column=0, columnspan=2,
                               sticky="ew", pady=(_s(13), 0))

        # --- Recording panel (hidden initially, shown when recording) ---
        self._recording_panel = tk.Frame(details_frame, background=C.BG_PRIMARY)
        # NOT packed initially — shown by _start_recording()

        rec_inner = tk.Frame(self._recording_panel, background=C.BG_PRIMARY)
        rec_inner.pack(fill="both", expand=True, padx=4, pady=4)

        # Recording status line
        self._rec_status_var = tk.StringVar(value="")
        self._rec_status_label = tk.Label(
            rec_inner, textvariable=self._rec_status_var,
            font=(SYSTEM_FONT, _fs(11)), foreground=C.TEXT_SECONDARY,
            background=C.BG_PRIMARY, anchor="w",
        )
        self._rec_status_label.pack(fill="x", pady=(0, 6))

        # Audio level bar
        self._rec_level_frame = tk.Frame(rec_inner, background=C.BORDER_CARD, height=6)
        self._rec_level_frame.pack(fill="x", pady=(0, 8))
        self._rec_level_frame.pack_propagate(False)
        # Red, not brand blue: the level meter reads as live capture.
        self._rec_level_bar = tk.Frame(self._rec_level_frame, background=C.BTN_DESTRUCTIVE_FG, width=0)
        self._rec_level_bar.place(x=0, y=0, relheight=1.0, width=0)

        # Recording toolbar (copy, clear, save). It is packed against the
        # bottom, and packed before the transcript, so the row that keeps
        # the user's words has its height reserved before the box is
        # offered what is left. The box asks for more height than this
        # panel ever has, and a row packed after it is handed nothing.
        rec_toolbar = tk.Frame(rec_inner, background=C.BG_PRIMARY)
        rec_toolbar.pack(side="bottom", fill="x", pady=(6, 0))
        self._make_button(rec_toolbar, text="Copy", command=self._copy_rec_text).pack(side="left", padx=(0, 6))
        self._make_button(rec_toolbar, text="Clear", command=self._clear_rec_text).pack(side="left", padx=(0, 6))
        self._make_button(rec_toolbar, text="Save to file", command=self._save_rec_text).pack(side="left")

        # Recording text area (same pattern as preview_text)
        rec_text_frame = tk.Frame(rec_inner, background=C.BG_PRIMARY)
        rec_text_frame.pack(fill="both", expand=True)
        self._rec_text = tk.Text(
            rec_text_frame, height=14, wrap="word",
            font=(SYSTEM_FONT, _fs(12)),
            background=C.BG_ELEVATED, foreground=C.TEXT_PRIMARY,
            insertbackground=C.TEXT_PRIMARY,
            relief="flat", borderwidth=0,
            highlightthickness=1, highlightbackground=C.BORDER_CARD,
            highlightcolor=C.BORDER_CARD,
            padx=self._s(12), pady=self._s(10),
            spacing1=self._s(2), spacing3=self._s(8),
        )
        self._rec_text.tag_configure("rtl", justify="right")
        self._rec_text.tag_configure("ltr", justify="left")
        self._rec_vsb = ttk.Scrollbar(rec_text_frame, orient="vertical",
                                      command=self._rec_text.yview)
        self._rec_text.pack(side="left", fill="both", expand=True)
        # The bar is left unpacked: sync_transcript_scrollbar puts it on
        # screen, and only while the transcript runs past the box.
        self._rec_text.configure(
            yscrollcommand=lambda first, last: sync_transcript_scrollbar(
                self._rec_vsb, self._rec_text, first, last))

        # --- Run details (hidden initially, replace idle panel on first run) ---
        self._run_details_frame = ttk.Frame(details_frame)
        # NOT packed initially — shown by _show_stats() on first run

        # --- Run card: the file under way, stated once ---
        # The 4px edge carries the run's colour; it turns amber on a pause.
        self._run_card_edge = tk.Frame(self._run_details_frame,
                                       background=self.CLR_RUNNING_ACCENT)
        self._run_card_edge.pack(fill="x", pady=(0, _s(8)))
        run_card = tk.Frame(self._run_card_edge, background=C.BG_CARD,
                            highlightbackground=C.BORDER_CARD,
                            highlightcolor=C.BORDER_CARD,
                            highlightthickness=1)
        run_card.pack(fill="both", padx=(_s(4), 0))
        run_inner = tk.Frame(run_card, background=C.BG_CARD,
                             padx=_s(14), pady=_s(12))
        run_inner.pack(fill="x")

        self._run_pct_var = tk.StringVar(value="0%")
        self._run_pct_label = tk.Label(
            run_inner, textvariable=self._run_pct_var,
            font=(SYSTEM_FONT, _fs(30), "bold"), background=C.BG_CARD,
            foreground=self.CLR_RUNNING_FG, anchor="w",
            borderwidth=0, padx=0)
        self._run_pct_label.pack(fill="x")

        # The bar: one track, following the figure above it over the
        # whole file. The label beneath names the stage the run is in.
        self.current_progress = ttk.Progressbar(run_inner,
                                                mode="determinate")
        self.current_progress.pack(fill="x", pady=(_s(10), 0))
        self._run_stage_var = tk.StringVar(value="")
        tk.Label(run_inner, textvariable=self._run_stage_var,
                 font=self.FONT_SMALL, background=C.BG_CARD,
                 foreground=C.TEXT_TERTIARY, anchor="w",
                 borderwidth=0, padx=0).pack(fill="x", pady=(_s(3), 0))

        # How long is left, and the way in to the run's own totals.
        info_row = tk.Frame(run_inner, background=C.BG_CARD)
        info_row.pack(fill="x", pady=(_s(12), 0))
        self._run_time_left_var = tk.StringVar(value="")
        tk.Label(info_row, textvariable=self._run_time_left_var,
                 font=self.FONT_SMALL, background=C.BG_CARD,
                 foreground=C.TEXT_SECONDARY, anchor="w",
                 borderwidth=0, padx=0).pack(side="left")
        self._run_details_open = False
        # What the Details text last rendered, and at what width: the
        # refresh skips the rewrite when neither moved.
        self._details_rendered: Optional[str] = None
        self._details_measured_width: Optional[int] = None
        self._run_details_link = tk.Label(
            info_row, text="Details ▾", font=self.FONT_SMALL,
            background=C.BG_CARD, foreground=self.CLR_RUNNING_ACCENT,
            cursor="hand2", borderwidth=0, padx=0)
        self._run_details_link.pack(side="right")
        self._run_details_link.bind("<Button-1>",
                                    lambda _e: self._toggle_run_details())

        self._run_details_panel = tk.Frame(run_inner, background=C.BG_CARD)
        # NOT packed — opened by Details
        tk.Frame(self._run_details_panel, height=1,
                 background=C.BORDER_CARD).pack(fill="x")
        # A Text rather than a Label so the figures in each sentence can
        # carry their own weight. Never focusable and never editable: it is
        # three sentences, not a field.
        self._run_details_text = tk.Text(
            self._run_details_panel, height=3, wrap="word",
            font=self.FONT_LABEL, background=C.BG_CARD,
            foreground=C.TEXT_SECONDARY, relief="flat", borderwidth=0,
            highlightthickness=0, takefocus=0, cursor="",
            # A paragraph break must read as one: at the wrap pitch it
            # disappeared, and the sentences ran together as a block.
            padx=0, pady=0, spacing1=self._s(7))
        # Weight alone: bold plus a darker ink was two emphases on one
        # numeral, and the sentences fragmented into islands.
        self._run_details_text.tag_configure(
            "figure", font=self.FONT_LABEL_BOLD)
        self._run_details_text.pack(fill="x", pady=(_s(11), 0))
        self._run_details_text.configure(state="disabled")
        # The controls that act on the run, in the card that describes it.
        # The rule above them is the card's own division, so Details opens
        # between the figures and the buttons rather than past them.
        self._run_footer_rule = tk.Frame(run_inner, height=1,
                                         background=C.BORDER_CARD)
        self._run_footer_rule.pack(fill="x", pady=(_s(13), 0))
        self._run_footer = tk.Frame(run_inner, background=C.BG_CARD)
        self._run_footer.pack(fill="x", pady=(_s(12), 0))
        self._run_controls = ttk.Frame(self._run_footer)
        # NOT packed initially — shown by _show_run_controls()
        # Pause and Resume are one control in two states, so only the one
        # that can act is on screen. Resume takes the accent: it is what the
        # window is waiting for while a run is held.
        # On the card the chips sit at 1.1:1 against its fill; a hairline
        # of their own is what keeps them reading as controls.
        self.pause_button = self._make_button(
            self._run_controls, text="Pause", command=self.pause_processing,
            highlightbackground=C.BORDER_CARD)
        self.resume_button = self._make_button(
            self._run_controls, text="Resume", command=self.resume_processing,
            variant="primary")
        self.stop_button = self._make_button(
            self._run_controls, text="Stop after this file",
            command=self.request_stop_after_current,
            highlightbackground=C.BORDER_CARD)
        self.stop_button.pack(side="left", padx=(_s(6), 0))
        self.cancel_button = self._make_button(
            self._run_footer, text="Cancel", command=self.request_cancel_now,
            variant="destructive", highlightbackground=C.BORDER_CARD)
        # NOT packed initially — shown alongside _run_controls when running

        # The text panel: one panel, holding the transcript.
        # Left inset matches the cards' rail, right runs to their edge,
        # the gap above is the cards' own 8px, and the box ends level
        # with the queue's — one grid, one gap.
        self._text_panel = ttk.Frame(self._run_details_frame,
                                     padding=(4, 0, 0, 0))
        self._text_panel.pack(fill="both", expand=True)

        # One bordered box holds the header, the text and the copy strip, so
        # the panel's own edge runs around all three. Drawn here rather than
        # on the Text itself, which would put that edge between the file's
        # name and the text it names.
        preview_tab = tk.Frame(self._text_panel, background=C.BG_ELEVATED,
                               highlightbackground=C.BORDER_CARD,
                               highlightcolor=C.BORDER_CARD,
                               highlightthickness=1)
        preview_tab.pack(fill="both", expand=True)

        # The header names the file the panel is holding: its name on the
        # left, its length and speakers on the right. Two labels rather than
        # one string — a single anchor cannot put text at both ends, and an
        # RTL name and an LTR duration in one run scramble.
        self._transcript_header = tk.Frame(preview_tab,
                                           background=C.BG_ELEVATED)
        self._transcript_header_var = tk.StringVar(value="")
        self._transcript_meta_var = tk.StringVar(value="")
        tk.Label(self._transcript_header,
                 textvariable=self._transcript_header_var,
                 font=self.FONT_LABEL_BOLD, background=C.BG_ELEVATED,
                 foreground=C.TEXT_PRIMARY, anchor="w", borderwidth=0,
                 padx=0).pack(side="left", padx=(self._s(12), 0),
                              pady=self._s(7))
        tk.Label(self._transcript_header,
                 textvariable=self._transcript_meta_var,
                 font=self.FONT_SMALL, background=C.BG_ELEVATED,
                 foreground=C.TEXT_TERTIARY, anchor="e", borderwidth=0,
                 padx=0).pack(side="right", padx=(0, self._s(12)),
                              pady=self._s(7))
        self._transcript_rule = tk.Frame(preview_tab, height=1,
                                         background=C.BORDER_CARD)
        # NOT packed — shown while the panel holds one file's transcript

        # The panel's bottom edge, on screen once there is text to copy.
        self._copy_row = tk.Frame(preview_tab, background=C.COPY_STRIP_BG,
                                  highlightthickness=0)
        self._copy_preview_btn = tk.Label(
            self._copy_row, text="Copy to clipboard", font=self.FONT_SMALL,
            background=C.COPY_STRIP_BG, foreground=C.ACCENT,
            cursor="hand2", borderwidth=0,
            padx=self._s(12), pady=self._s(5))
        self._copy_preview_btn.pack(side="right")
        self._copy_preview_btn.bind("<Button-1>",
                                    lambda _e: self._copy_preview_text())
        self._copy_preview_btn.bind(
            "<Enter>",
            lambda _e: self._copy_preview_btn.configure(
                foreground=C.ACCENT_PRESS))
        self._copy_preview_btn.bind(
            "<Leave>",
            lambda _e: self._copy_preview_btn.configure(
                foreground=C.ACCENT))

        self._preview_container = ttk.Frame(preview_tab)
        preview_container = self._preview_container
        preview_container.pack(fill="both", expand=True)
        self.preview_text = tk.Text(
            preview_container, height=14, wrap="word",
            font=(SYSTEM_FONT, _fs(11)),
            background=C.BG_ELEVATED, foreground=C.TEXT_PRIMARY,
            insertbackground=C.TEXT_PRIMARY,
            relief="flat", borderwidth=0, highlightthickness=0,
            padx=self._s(12), pady=self._s(8),
            spacing1=self._s(1), spacing3=self._s(4),
        )
        # RTL/LTR tag for Hebrew vs other languages
        self.preview_text.tag_configure("rtl", justify="right")
        self.preview_text.tag_configure("ltr", justify="left")
        # A speaker's name opens their turn, so it carries the weight and
        # the colour the active row does rather than reading as more text.
        for tag, justify in (("speaker_rtl", "right"), ("speaker_ltr", "left")):
            self.preview_text.tag_configure(
                tag, justify=justify, font=(SYSTEM_FONT, _fs(11), "bold"),
                foreground=C.STATUS_RUNNING_FG)
        # A status line shown while the pane holds no transcript, styled as
        # furniture rather than content — tertiary and centered, so it can
        # never be read as transcript text.
        self.preview_text.tag_configure(
            "placeholder", justify="center", foreground=C.TEXT_TERTIARY)
        # The pane is a reader, not a field: it stays disabled at rest and
        # every writer lifts the lock around its own insert, the same way
        # the Details text does. Selection and Copy still work on a
        # disabled Text; the caret and the keystrokes go.
        self.preview_text.configure(state="disabled", takefocus=0)
        self._preview_vsb = ttk.Scrollbar(preview_container, orient="vertical",
                                          command=self.preview_text.yview)
        self.preview_text.pack(side="left", fill="both", expand=True)
        # Shown by the same rule the live transcript uses, and left unpacked
        # until the text runs past the box.
        self.preview_text.configure(
            yscrollcommand=lambda first, last: sync_transcript_scrollbar(
                self._preview_vsb, self.preview_text, first, last))

        # The queue is empty at launch, and the list has to say so before
        # anything has been added for it to react to.
        self._update_empty_state()
        self._apply_tooltips()

    # --- Keyboard shortcuts ---

    def _from_main_window(self, event) -> bool:
        """Whether *event* was typed into the main window.

        The application shortcuts are bound with bind_all, whose bindtag sits
        behind every widget in every window, so without this a shortcut typed
        into a dialog reaches the main window behind it. A dialog that wants
        one of these keys binds it and returns "break"; this covers the ones
        that have no reason to think about it. A call with no event is the
        app invoking the shortcut itself, which is always the main window.
        """
        if event is None:
            return True
        try:
            return event.widget.winfo_toplevel() is self
        except (AttributeError, tk.TclError):
            # A widget with no Python wrapper, or one already destroyed.
            # Every main-window widget has both, so this is neither.
            return False

    def _on_ctrl_enter(self, event=None) -> None:
        """Ctrl+Enter: start transcription (if ready and not running)."""
        if not self._from_main_window(event):
            return
        if not self._run_active():
            if not self.readiness_var.get():  # no issues blocking start
                self.start_transcription()

    def _on_escape(self, event=None) -> None:
        """Escape: confirm, then cancel a running transcription.

        Escape closes a dialog everywhere else in the app, so it must not
        reach the run behind one either - see _from_main_window.
        """
        if not self._from_main_window(event):
            return
        if not (self.worker_thread and self.worker_thread.is_alive()):
            return
        if not messagebox.askyesno(
            "Cancel transcription?",
            "Stop the running transcription?\n\n"
            "Files already written are kept. The file being transcribed now "
            "is lost and will need to be run again.",
            parent=self,
        ):
            return
        # The run can end while the dialog is open; cancel only one still
        # in progress.
        if self.worker_thread and self.worker_thread.is_alive():
            self.request_cancel_now()

    def _on_focus_in(self, event=None) -> None:
        """Auto-refresh model list when window regains focus (debounced, 10s)."""
        now = time.monotonic()
        if now - self._last_focus_refresh < 10.0:
            return  # debounce: skip if refreshed within last 10 seconds
        if self.worker_thread and self.worker_thread.is_alive():
            return  # don't refresh during a running job
        self._last_focus_refresh = now
        self.refresh_models()

    def _on_close(self) -> None:
        """Handle window close, confirming anything a quit would destroy.

        Two things are worth a prompt: a transcription in flight, and dictated
        text that has not been saved. The dictation pane is a plain text
        widget with no backing file, so quitting discards it — the same loss
        the Clear button already confirms.
        """
        if self.worker_thread and self.worker_thread.is_alive():
            if not messagebox.askyesno(
                "Quit?",
                "A transcription is running. Quit anyway?",
                parent=self,
            ):
                return
        if self._unsaved_dictation():
            # Starting a transcription puts the run panel over the dictation
            # pane, so this warning could name text the user could not see.
            # Show it again before asking, so "Cancel" leads somewhere — but
            # never over a live run: that panel carries the progress, the log
            # and the activity list, and nothing re-packs it mid-run. The
            # split is left as it is: widening here would drop the one the
            # pane remembers to put back.
            if not self._run_active():
                self._show_recording_panel()
            if not messagebox.askyesno(
                "Quit?",
                "The dictated text has not been saved and will be lost. "
                "Quit anyway?",
                parent=self,
            ):
                return
        if self.worker_thread and self.worker_thread.is_alive():
            # The prompt above asked; this acts on the answer. The worker is
            # a daemon thread, so a window that simply went would leave it
            # transcribing until the interpreter exits and then kill it
            # wherever it stood — including part way through writing a
            # transcript, which leaves a file that looks finished and is not.
            # The wait is bounded because loading a model cannot be
            # interrupted: a run still inside that never sees the flag, and
            # is writing nothing that a quit could damage.
            self._session.cancel()
            self.worker_thread.join(timeout=QUIT_STOP_TIMEOUT_S)
        if self._recorder is not None:
            # wait=False: never join recorder threads on the main thread
            # while closing — they are daemons, process exit reaps them.
            self._recorder.stop(wait=False)
            self._recorder = None
        # Persist settings changed since the last run start — best
        # effort: a save failure must never block quitting.
        try:
            self.save_config_from_ui()
        except Exception:
            logger.debug("Config save on close failed", exc_info=True)
        self._sleep_inhibitor.release()
        self._cancel_scheduled()
        self.destroy()

    def _cancel_scheduled(self) -> None:
        """Take every repeating callback off the clock.

        Tk fires a scheduled callback by name, and a name belonging to a
        window that has been destroyed raises into the event loop instead —
        where a packaged build has no console for it to reach. One owner for
        the whole set, so a new ticker has one place to register itself.
        """
        self._stop_elapsed_ticker()
        self._stop_vram_ticker()
        self._stop_pause_blink()
        for attr in ("_event_poll_id", "_selftest_poll_id"):
            after_id = getattr(self, attr, None)
            if not after_id:
                continue
            try:
                self.after_cancel(after_id)
            except tk.TclError:
                # Already fired or already cancelled; either way it is off.
                pass
            setattr(self, attr, None)

    def _unsaved_dictation(self) -> bool:
        """True when the dictation pane holds text that is not yet on disk.

        Keyed on the text rather than on the microphone being live, so
        stopping dictation and then quitting is covered too — and compared
        against what was last saved, so the prompt does not claim a loss
        immediately after a successful save. The pane may not exist at all:
        live recording is behind an experimental toggle.
        """
        widget = getattr(self, "_rec_text", None)
        if widget is None:
            return False
        try:
            current = widget.get("1.0", "end-1c").strip()
        except tk.TclError:
            return False
        return bool(current) and current != getattr(self, "_rec_saved_text", "")

    # --- The plan card: what a Start would do -----------------------------

    def _output_is_beside_audio(self) -> bool:
        """Whether every queued file already lives in the output folder."""
        out_dir = self.output_dir_var.get().strip()
        if not out_dir or not self.file_paths:
            return False
        out = Path(out_dir)
        return all(Path(p).parent == out for p in self.file_paths)

    def _plan_row_values(self) -> List[tuple]:
        """The five settings the plan card states, as (label, value).

        These five are every everyday choice a run makes; the Settings
        window holds none of them. Each reads its tk var directly, and the
        words themselves come from the presenter.
        """
        formats = [f for f, var in self.format_vars.items() if var.get()]
        out_dir = self.output_dir_var.get().strip()
        language = self.language_var.get()
        return [
            ("Language", presenter.language_row(
                LANGUAGE_DISPLAY.get(language, language),
                self.task_var.get() == "translate")),
            ("Accuracy", presenter.accuracy_row(self.speed_preset_var.get())),
            ("Speakers", presenter.speakers_row(
                bool(self.diarize_var.get()),
                int(self._speakers_within_menu(self.num_speakers_var.get())))),
            ("Save as", presenter.formats_row(formats)),
            ("Save to", presenter.save_to_row(
                Path(out_dir).name if out_dir else "",
                self._output_is_beside_audio())),
        ]

    def _model_is_ready(self) -> bool:
        """Whether this language's model is already on the computer.

        A language with no model at all is not ready either — the line
        that says so is not the one painted in the success colour.
        """
        label = self.model_var.get()
        return bool(label) and self.model_sources.get(label) != "hub"

    def _plan_readiness_line(self) -> str:
        """Whether the model this language needs is already on the computer."""
        language = self.language_var.get()
        language = LANGUAGE_DISPLAY.get(language, language)
        label = self.model_var.get()
        if not label:
            return f"No model is available for {language} yet."
        _friendly, _lang_tag, size = parse_model_label(label)
        return presenter.readiness_line(language, self._model_is_ready(), size)

    def _startable_paths(self) -> List[str]:
        """The files a Start would actually run.

        Queued, plus the cancelled rows Start puts back (see
        `_requeue_cancelled`). A session that has already transcribed
        something goes on listing those rows, and counting them would have
        the line contradict the button beside it.
        """
        statuses = self.file_status
        return [p for p in self.file_paths
                if statuses.get(p, QUEUED) in (QUEUED, CANCELLED)]

    def _plan_subtitle(self) -> str:
        """The line above the plan card: what a Start would take on.

        The total is marked "+" while any file's length is still being
        probed, the same way the queue summary marks it.
        """
        startable = self._startable_paths()
        known = [self.file_durations[p] for p in startable
                 if self.file_durations.get(p)]
        total_sec = sum(known)
        audio = None
        if total_sec:
            audio = format_hms(total_sec) + (
                "" if len(known) == len(startable) else "+")
        # Named as waiting only where the queue holds finished rows too;
        # on a fresh queue every file is waiting and saying so is noise.
        waiting = len(startable) != len(self.file_paths)
        return presenter.plan_subtitle(len(startable), audio, waiting=waiting)

    def _refresh_queue_subtitle(self, added: int = 0) -> None:
        """Say what to do with the list as it now stands."""
        has_transcripts = any(self.file_outputs.get(p) for p in self.file_paths)
        self._queue_subtitle.configure(
            text=presenter.queue_subtitle(has_transcripts, added))

    def _confirm_first_download(self, model_spec: str = "") -> bool:
        """Ask once per model before a multi-GB first-use download.

        Once per model rather than once per run: the size is news the first
        time and noise every time after. When the model cache still holds a
        model this one replaced, the same prompt offers to free that space.

        Given a *model_spec*, the question is asked about that model and
        answered from the disk rather than from the label on screen. Dictation
        transcribes with faster-whisper whichever engine the model list was
        built for, so the list can name a model held in a different format
        from the one dictation loads, and only the disk knows whether the copy
        that will load is already here.
        """
        if model_spec:
            spec = model_spec
            # On disk under either name: a folder the user keeps themselves,
            # or a repository already in the model cache.
            if Path(spec).exists() or cached_model_dir(spec) is not None:
                return True
            friendly, _lang, size_str = parse_model_label(
                friendly_label(spec, "hub"))
        else:
            label = self.model_var.get()
            if self.model_sources.get(label) != "hub":
                return True
            spec = self.model_map.get(label, "")
            friendly, _lang, size_str = parse_model_label(label)
        confirmed = self.config_data.get("download_confirmed_models", [])
        if spec in confirmed:
            return True
        if not self._ask_first_download(friendly, size_str,
                                       self._superseded_on_disk(spec)):
            return False
        self.config_data["download_confirmed_models"] = confirmed + [spec]
        return True

    def _superseded_on_disk(self, model_spec: str) -> List[dict]:
        """Describe models *model_spec* replaced that still occupy the cache.

        Each entry carries the repo id, the name the UI shows it under, and its
        measured size. Only models inside a known cache root are listed, so a
        directory the user manages themselves is never offered for removal.
        """
        found: List[dict] = []
        for old_spec in superseded_by(model_spec):
            cache_dir = cached_model_dir(old_spec)
            if cache_dir is None:
                continue
            info = KNOWN_MODELS.get(old_spec)
            name = info["friendly"] if info else old_spec
            measured = dir_size_bytes(cache_dir)
            found.append({
                "spec": old_spec,
                "name": name,
                "bytes": measured or 0,
            })
        return found

    def _remove_superseded(self, superseded: List[dict]) -> None:
        """Delete superseded models, reporting only what was actually freed."""
        freed = 0
        removed_count = 0
        failed = []
        for entry in superseded:
            removed = delete_cached_model(entry["spec"])
            if removed is None:
                failed.append(entry["name"])
                continue
            removed_count += 1
            freed += removed
        # A removal is worth reporting even when its size went unmeasured, so
        # the count drives the message and the size only qualifies it.
        if removed_count:
            reclaimed = f", freeing {format_gb(freed)}" if freed else ""
            self.log(f"Removed {plural(removed_count, 'model')} "
                     f"no longer in use{reclaimed}.")
        for name in failed:
            # Ordinary on Windows, where another program may hold model.bin.
            self.log(f"{name} could not be removed right now. It can be "
                     f"deleted from the model folder in Settings.",
                     level="warning")

    def _ask_first_download(self, friendly: str, size_str: str,
                            superseded: List[dict]) -> bool:
        """Confirm a first-use model download. True to proceed.

        A third button appears only when a superseded model is on disk, so the
        space can be reclaimed at the one moment the user is already thinking
        about model downloads. Removal is opt-in; the plain download is the
        default action.
        """
        _s = self._s
        size_text = f" ({size_str})" if size_str else ""
        dlg = tk.Toplevel(self)
        dlg.withdraw()
        dlg.title("Download the transcription model?")
        dlg.resizable(False, False)
        dlg.transient(self)
        if self._icon_path:
            dlg.iconbitmap(self._icon_path)

        frame = ttk.Frame(dlg, padding=_s(24))
        frame.pack(fill="both", expand=True)
        wrap = _s(420)
        ttk.Label(frame, wraplength=wrap, justify="left",
                  font=self.FONT_VALUE,
                  text=f"{friendly}{size_text} has not been downloaded yet."
                  ).pack(anchor="w")
        ttk.Label(frame, wraplength=wrap, justify="left", font=self.FONT_LABEL,
                  text="It downloads once and is reused for every later run."
                  ).pack(anchor="w", pady=(_s(6), 0))

        old_total = sum(e["bytes"] for e in superseded)
        # Below a tenth of a gigabyte the figure rounds to "0.0 GB", which reads
        # as a mistake — an interrupted download can leave that little behind.
        old_size = format_gb(old_total) if old_total >= 100_000_000 else ""
        if superseded:
            names = ", ".join(e["name"] for e in superseded)
            reclaim = f" ({old_size})" if old_size else ""
            ttk.Label(
                frame, wraplength=wrap, justify="left", font=self.FONT_LABEL,
                foreground=C.TEXT_SECONDARY,
                text=(f"HebrewScribe no longer uses {names}{reclaim}, which is "
                      f"still on this computer. You can remove it now, or keep "
                      f"it and delete it later from the model folder in "
                      f"Settings.")
            ).pack(anchor="w", pady=(_s(12), 0))

        # "cancel" unless a button says otherwise: every dismissal path — the
        # window's close box, Escape, the Cancel button — lands here.
        outcome = {"action": "cancel"}

        def _finish(action: str) -> None:
            outcome["action"] = action
            dlg.destroy()

        row = ttk.Frame(frame)
        row.pack(fill="x", pady=(_s(20), 0))
        self._make_button(row, text="Download", variant="primary",
                          command=lambda: _finish("download")
                          ).pack(side="right")
        if superseded:
            free_label = (f"Download and free {old_size}" if old_size
                          else "Download and remove the old model")
            self._make_button(row, text=free_label,
                              command=lambda: _finish("download_and_remove")
                              ).pack(side="right", padx=(0, _s(8)))
        self._make_button(row, text="Cancel", command=lambda: _finish("cancel")
                          ).pack(side="left")

        # Escape and Return answer differently here, so this dialog wires its
        # own keys rather than using _bind_dialog_dismiss — but it owes the
        # same "break": <Escape> is bound with bind_all to cancel a run.
        def _key(action):
            def _handler(_event=None) -> str:
                _finish(action)
                return "break"
            return _handler

        dlg.protocol("WM_DELETE_WINDOW", lambda: _finish("cancel"))
        dlg.bind("<Escape>", _key("cancel"))
        dlg.bind("<Return>", _key("download"))
        self._center_dialog(dlg)
        dlg.grab_set()
        self.wait_window(dlg)

        if outcome["action"] == "cancel":
            return False
        if outcome["action"] == "download_and_remove":
            self._remove_superseded(superseded)
        return True

    def _copy_preview_text(self) -> None:
        """Copy the preview text content to the system clipboard."""
        text = self.preview_text.get("1.0", "end-1c").strip()
        if text:
            self.clipboard_clear()
            self.clipboard_append(text)

    def _get_preview_text_tag(self) -> str:
        """Return 'rtl' if current language is Hebrew, else 'ltr'."""
        lang = self.language_var.get().strip()
        return "rtl" if lang == "he" else "ltr"

    def sync_queue_bars(self) -> None:
        """Re-decide both queue scrollbars from the view as it stands now.

        The scroll commands fire only when Tk's own view fractions change, and
        two things that should hide a bar do not change them: removing the
        last row, and the panel resizing around unchanged columns. One owner
        for the pair, called from both.
        """
        tree = getattr(self, "file_tree", None)
        hsb = getattr(self, "_queue_hsb", None)
        vsb = getattr(self, "_queue_vsb", None)
        if tree is None or hsb is None or vsb is None:
            return
        try:
            has_rows = bool(tree.get_children())
            sync_queue_scrollbar(hsb, *tree.xview(), tree.winfo_width(),
                                 has_rows=has_rows)
            sync_queue_scrollbar(vsb, *tree.yview(), tree.winfo_height(),
                                 has_rows=has_rows)
        except tk.TclError:
            # A destroyed or mid-rebuild tree: the next call settles it.
            logger.debug("Queue scrollbar sync skipped", exc_info=True)

    def _bind_dialog_dismiss(self, dlg, dismiss) -> None:
        """Wire every way of closing *dlg* to one call.

        The close box, Escape and Return all go through *dismiss*, so a guard
        flag or a saved value cannot be skipped by picking a different exit.
        The key bindings return "break": <Escape> is bound with bind_all to
        cancel a run, and without it dismissing a dialog mid-run would raise
        the cancel prompt behind the closing window.
        """
        def _dismiss(event=None) -> str:
            dismiss()
            return "break"

        dlg.protocol("WM_DELETE_WINDOW", _dismiss)
        dlg.bind("<Escape>", _dismiss)
        dlg.bind("<Return>", _dismiss)
        return _dismiss

    def _center_dialog(self, dlg) -> None:
        """Centre a modal on the main window and show it there.

        The dialog reaches the screen once, already in place. Callers build
        it withdrawn — setting a window's icon is enough to put it on
        screen, at Tk's own default size — and this is what shows it, so
        the size comes from what the content asks for rather than from a
        window that has never been measured. Callers take their grab after
        this returns, on a window the user can see.

        A modal holds a grab, so one that landed fully off-screen would look
        like a frozen app. min before max so the top-left corner wins when
        both bounds conflict. Aqua does not always hand a window raised
        from hidden the focus, and a modal that has not got it takes no
        keys, so on macOS this asks.
        """
        dlg.withdraw()
        dlg.update_idletasks()
        w, h = dlg.winfo_reqwidth(), dlg.winfo_reqheight()
        x = self.winfo_x() + (self.winfo_width() - w) // 2
        y = self.winfo_y() + (self.winfo_height() - h) // 2
        x = max(0, min(x, self.winfo_screenwidth() - w))
        y = max(0, min(y, self.winfo_screenheight() - h))
        dlg.geometry(f"+{x}+{y}")
        dlg.deiconify()
        dlg.focus_set()
        if sys.platform == "darwin":
            try:
                dlg.focus_force()
            except tk.TclError:
                logger.debug("Could not focus the dialog", exc_info=True)

    def _reset_preview(self) -> None:
        """Clear the preview pane and the paragraph state that tracks it.

        Only the pane: each file's own lines are kept, so a finished row can
        still open its text after the run has moved on.
        """
        self._discard_reveal()
        self.preview_text.configure(state="normal")
        self.preview_text.delete("1.0", "end")
        self.preview_text.configure(state="disabled")
        self._preview_has_content = False
        self._preview_labeled = False
        self._stop_reading()
        self._show_transcript_header(None)
        self._update_copy_link()

    def _stop_reading(self) -> None:
        """Note that no row's transcript is on screen any more.

        The word a row shows is what the panel is holding, so whatever
        empties the panel has to reach the row that claimed it.
        """
        previous, self._reading_path = self._reading_path, None
        if previous:
            self.set_tree_row(previous)

    def _update_copy_link(self) -> None:
        """Offer the copy only while the panel holds something to copy."""
        row = getattr(self, "_copy_row", None)
        if row is None:
            return
        if self._preview_has_content and not row.winfo_manager():
            # Before the text in the packing order, or the text — which
            # expands — takes the height the strip needs.
            row.pack(fill="x", side="bottom",
                     before=self._preview_container)
        elif not self._preview_has_content and row.winfo_manager():
            row.pack_forget()

    def _set_preview_placeholder(self, message: str) -> None:
        """Show a status line in the preview pane while it holds no transcript.

        Never overwrites real transcript text — once a segment has arrived the
        pane belongs to the file being transcribed.
        """
        if self._preview_has_content:
            return
        self.preview_text.configure(state="normal")
        self.preview_text.delete("1.0", "end")
        self.preview_text.insert("end", message + "\n", "placeholder")
        self.preview_text.configure(state="disabled")

    def _append_preview(self, text: str, speaker_label: Optional[str] = None,
                        new_turn: bool = True) -> None:
        """Add streamed transcript text under the current speaker's label.

        Each segment keeps its own line. A Text line that grows without bound
        is re-laid-out on every touch, and the cost climbs into whole seconds
        per update well before a long turn ends — a lecture or a dictated
        recording is one turn for an entire file. Every line is written once
        and never rewritten, so the pane costs the same at segment 500 as at
        segment 2. Direction marks are applied per line, which is also what
        keeps Hebrew from scrambling.

        The pane therefore shows the same paragraphs as the .txt, with each
        segment on its own line where the file joins a turn into one run of
        text.

        A blank line separates one speaker's turn from the next. Without
        speaker information there are no turns — every segment opens its own
        paragraph — so the separator is used only where a label is involved,
        which keeps that stream the running list of lines it reads as.
        """
        if self._reading_path is not None:
            # A finished file's transcript is on screen and this segment
            # belongs to another file, so the pane goes back to the run.
            self._stop_reading()
            self._show_transcript_header(None)
            self._preview_has_content = False
        if not self._preview_has_content:
            # The pane holds a status line or nothing; either way it is ours.
            self._discard_reveal()
            self.preview_text.configure(state="normal")
            self.preview_text.delete("1.0", "end")
            self.preview_text.configure(state="disabled")

        tag = self._get_preview_text_tag()
        rtl = tag == "rtl"

        speaker_tag = "speaker_rtl" if rtl else "speaker_ltr"
        lines = []
        if new_turn:
            if self._preview_has_content and (speaker_label
                                              or self._preview_labeled):
                lines.append(("\n", tag))
            if speaker_label:
                lines.append(
                    (self._bidi_display(f"{speaker_label}:", rtl) + "\n",
                     speaker_tag))
                self._note_speaker(speaker_label)
            self._preview_labeled = bool(speaker_label)
        lines.append((self._bidi_display(text, rtl) + "\n", tag))

        for line, line_tag in lines:
            self._queue_reveal(line, line_tag)
        if speaker_label and self._reading_path is None:
            self._show_transcript_header(self._current_file_path)
        self._preview_has_content = True
        self._update_copy_link()
        self._remember_preview(lines)

    # --- The paced reveal ------------------------------------------------
    # The engine delivers transcript text in multi-second batches, and a
    # batch dumped into the pane at once leaves it dead between arrivals.
    # Text is queued in word-sized chunks instead and typed in on a short
    # ticker, paced to drain each batch in roughly the gap before the next
    # one — a pane that moves continuously while the run does. Every line
    # is recorded in file_previews at arrival, so pacing touches pixels
    # only: a flush, a copy of a finished file, or a reopened transcript
    # reads the same text a direct insert would have produced.

    _REVEAL_INTERVAL_MS = 100
    _REVEAL_DRAIN_SEC = 9.5
    # The floor keeps the tail of a burst from stretching without end;
    # the drain target keeps its head from emptying the buffer early.
    _REVEAL_MIN_PER_TICK = 0.5
    # Past this backlog the pacing has lost the engine for good; catching
    # up at once beats an ever-growing lag.
    _REVEAL_CAP = 600

    def _queue_reveal(self, line: str, tag: str) -> None:
        """Queue one finished line, broken at its spaces."""
        head = 0
        for i, ch in enumerate(line):
            if ch == " " and i >= head:
                self._reveal_queue.append((line[head:i + 1], tag))
                head = i + 1
        if head < len(line):
            self._reveal_queue.append((line[head:], tag))
        self._start_reveal_ticker()

    def _start_reveal_ticker(self) -> None:
        if self._reveal_after_id is None and self._reveal_queue:
            self._reveal_after_id = self.after(self._REVEAL_INTERVAL_MS,
                                               self._reveal_tick)

    def _reveal_tick(self) -> None:
        self._reveal_after_id = None
        if not self._reveal_queue:
            return
        if len(self._reveal_queue) > self._REVEAL_CAP:
            self._flush_reveal()
            return
        drain = self._REVEAL_DRAIN_SEC
        eta = getattr(self, "_last_file_eta_s", None)
        if eta is not None:
            # The backlog must land empty as the pass ends rather than
            # dump there: near the end, the drain window narrows to the
            # time that is left.
            drain = min(drain, max(1.5, eta))
        if getattr(self, "_last_pass_pct", 0.0) >= 93.0:
            # The pass says it is ending, whatever the estimate says: an
            # overstated ETA can keep the narrowing above from engaging,
            # and the tail then lands as a dump. The engine's last
            # throttled report can sit several percent shy of 100, so
            # the threshold leaves that margin.
            drain = min(drain, 2.0)
        ticks = drain * 1000.0 / self._REVEAL_INTERVAL_MS
        self._reveal_credit += max(len(self._reveal_queue) / ticks,
                                   self._REVEAL_MIN_PER_TICK)
        count = int(self._reveal_credit)
        if count:
            self._reveal_credit -= count
            self._insert_revealed(count)
        self._start_reveal_ticker()

    def _insert_revealed(self, count: int) -> None:
        if self._reading_path is not None:
            # A stored transcript took the pane. What was queued is already
            # in file_previews and must not be typed over it.
            self._reveal_queue.clear()
            return
        # Follow the text only for a reader already at the bottom — a
        # ticker that forces the view down would fight anyone scrolled up
        # to read.
        at_bottom = self.preview_text.yview()[1] >= 0.98
        self.preview_text.configure(state="normal")
        for _ in range(min(count, len(self._reveal_queue))):
            chunk, tag = self._reveal_queue.popleft()
            self.preview_text.insert("end", chunk, tag)
        self.preview_text.configure(state="disabled")
        if at_bottom:
            self.preview_text.see("end")
        # Text landing on screen is motion the liveness watcher must
        # count: the engine reports in multi-second batches, and only a
        # card where nothing at all moves should breathe.
        self._last_progress_mono = time.monotonic()

    def _flush_reveal(self) -> None:
        """Insert everything still queued, at once.

        Called wherever the pane must match the engine now: a pause, a
        failed run, anywhere the next thing drawn depends on it.
        """
        if self._reveal_after_id is not None:
            self.after_cancel(self._reveal_after_id)
            self._reveal_after_id = None
        self._reveal_credit = 0.0
        if self._reveal_queue:
            self._insert_revealed(len(self._reveal_queue))

    def _ramp_reveal(self, steps: int = 4) -> None:
        """Type out everything still queued over a few fast ticks.

        For the end of a file: the tail lands quickly but still lands as
        typing — a single-frame dump at the moment of highest attention
        breaks the rhythm the whole pass kept.
        """
        if self._reveal_after_id is not None:
            self.after_cancel(self._reveal_after_id)
            self._reveal_after_id = None
        self._reveal_credit = 0.0
        if not self._reveal_queue:
            return
        per_step = max(1, len(self._reveal_queue) // steps + 1)

        def _step():
            self._insert_revealed(per_step)
            if self._reveal_queue:
                self.after(100, _step)
        _step()

    def _discard_reveal(self) -> None:
        """Drop what is queued: the pane is being cleared or handed over.

        Nothing is lost — every queued line was recorded in file_previews
        when it arrived.
        """
        if self._reveal_after_id is not None:
            self.after_cancel(self._reveal_after_id)
            self._reveal_after_id = None
        self._reveal_credit = 0.0
        self._reveal_queue.clear()

    def _note_speaker(self, label: str) -> None:
        """Record that this file's run labelled another speaker.

        Counted from the labels that came back, never from the number the
        settings asked for — that is a hint, and a run may find fewer.
        """
        path_str = self._current_file_path
        if path_str:
            self.file_speakers.setdefault(path_str, set()).add(label)

    def _remember_preview(self, lines: List[tuple]) -> None:
        """Keep this file's transcript as the lines it was rendered from.

        Stored, never re-derived: opening the file again inserts each line
        once, with the tag it carried, the same way it arrived.
        """
        path_str = self._current_file_path
        if not path_str:
            return
        self.file_previews.setdefault(path_str, []).extend(lines)

    def _show_transcript_header(self, path_str: Optional[str]) -> None:
        """Name the file whose transcript the panel is showing.

        On screen whenever the panel holds one file's text, the run's own
        stream included: a filename is identity, not progress, so it repeats
        nothing the run card states.
        """
        if not path_str:
            self._transcript_header_var.set("")
            self._transcript_meta_var.set("")
            for part in (self._transcript_header, self._transcript_rule):
                if part.winfo_manager():
                    part.pack_forget()
            return
        self._transcript_header_var.set(bidi_name(Path(path_str).name))
        self._transcript_meta_var.set(presenter.transcript_meta(
            format_hms(self.file_durations.get(path_str)),
            len(self.file_speakers.get(path_str, ()))))
        for part in (self._transcript_rule, self._transcript_header):
            if not part.winfo_manager():
                part.pack(fill="x", side="top",
                          before=self.preview_text.master)

    def _open_transcript(self, path_str: str) -> None:
        """Show one finished file's transcript in the text panel.

        Each stored line goes in once; nothing is joined or re-wrapped, so
        a long transcript opens at the same cost per line as a short one.
        """
        kept = self.file_previews.get(path_str)
        if not kept:
            return
        previous = self._reading_path
        self._discard_reveal()
        self._reading_path = path_str
        self.preview_text.configure(state="normal")
        self.preview_text.delete("1.0", "end")
        for line, tag in kept:
            self.preview_text.insert("end", line, tag)
        self.preview_text.configure(state="disabled")
        self.preview_text.see("1.0")
        self._preview_has_content = True
        self._update_copy_link()
        self._show_transcript_header(path_str)
        for row in {previous, path_str}:
            if row:
                self.set_tree_row(row)

    def _apply_tooltips(self) -> None:
        """Attach hover tooltips to controls that benefit from explanation.

        The Settings dialog explains its controls inline, so only the
        main-window controls and the dialog widgets whose labels stay short
        carry tooltips.
        """
        if getattr(self, "diarize_device_combo", None) is not None:
            ToolTip(self.diarize_device_combo,
                    "Auto uses Apple Silicon GPU acceleration (MPS) when\n"
                    "available. Choose CPU on machines with 8 GB RAM.")
        ToolTip(self._btn_clear,
                "Clear the file list and this session's statistics")
        ToolTip(self.start_button, "Start transcription  (Ctrl+Enter)")
        ToolTip(self.pause_button, "Pause at the next safe point")
        ToolTip(self.resume_button, "Resume transcription")
        ToolTip(self.stop_button, "Finish the current file, then stop")
        ToolTip(self.cancel_button, "Cancel immediately  (Escape)")

    def _build_advanced_dialog(self) -> None:
        """Create the Settings dialog.

        The window's subject is the computer: what it transcribes with,
        whether it may sleep, and where its models are kept. What a run
        does is stated on the card in the main window, and no setting
        appears in both places. Two sections open on demand for the
        choices that are only reached when something is wrong.
        """
        _s = self._s
        self._adv_dialog = tk.Toplevel(self)
        self._adv_dialog.withdraw()
        self._adv_dialog.title("Settings")
        self._adv_dialog.geometry(f"{_s(620)}x{_s(560)}")
        self._adv_dialog.resizable(True, True)
        self._adv_dialog.minsize(_s(560), _s(300))
        if self._icon_path:
            self._adv_dialog.iconbitmap(self._icon_path)
        self._bind_dialog_dismiss(self._adv_dialog,
                                  self._dismiss_advanced_dialog)
        # Keep it above its owner instead of drifting behind the main window.
        self._adv_dialog.transient(self)
        self._adv_dialog.configure(background=C.BG_PRIMARY)

        # --- Header ---
        self._adv_header = tk.Frame(self._adv_dialog, background=C.BG_PRIMARY)
        self._adv_header.pack(fill="x", padx=_s(20), pady=(_s(14), 0))
        ttk.Label(self._adv_header, text="Settings",
                  font=self.FONT_SECTION).pack(anchor="w")
        self._adv_subtitle = ttk.Label(
            self._adv_header,
            text="How HebrewScribe uses this computer. What a run does is "
                 "on the card in the main window.",
            font=self.FONT_SMALL, foreground=C.TEXT_TERTIARY,
            wraplength=_s(560), justify="left")
        self._adv_subtitle.pack(anchor="w", pady=(0, _s(4)))

        # Shown only while a run is going: what it took, it keeps.
        self._adv_locked_note = tk.Frame(
            self._adv_dialog, background=C.STATUS_PAUSED_BG,
            highlightbackground=C.STATUS_PAUSED_FG, highlightthickness=1)
        tk.Label(self._adv_locked_note,
                 text="A run is going. These are the settings it started "
                      "with, and they stay as they are until it finishes.",
                 font=self.FONT_SMALL, background=C.STATUS_PAUSED_BG,
                 foreground=C.STATUS_PAUSED_FG, anchor="w", justify="left",
                 wraplength=_s(470), padx=_s(10), pady=_s(7)).pack(fill="x")

        # --- Footer, packed before the body so OK and Reset keep their row
        # however tall the column grows ---
        footer = tk.Frame(self._adv_dialog, background=C.BG_PRIMARY)
        footer.pack(side="bottom", fill="x", padx=_s(20), pady=(_s(10), _s(16)))
        tk.Frame(self._adv_dialog, background=C.BORDER_LIGHT, height=1).pack(
            side="bottom", fill="x", padx=_s(20))

        self._reset_btn = self._make_button(
            footer, text="Reset all settings",
            command=self._reset_to_recommended)
        self._reset_btn.pack(side="left")
        # Its reach is wider than this window, so the tooltip says so: the
        # choices on the run card move too. The engine and the
        # live-recording opt-in stay where the user put them.
        ToolTip(self._reset_btn,
                "Return every transcription choice to the values\n"
                "HebrewScribe ships with, including the ones on the\n"
                "run card in the main window.")
        # OK closes; changes apply as they are made.
        self._make_button(
            footer, text="    OK    ", variant="primary",
            command=self._dismiss_advanced_dialog).pack(side="right")

        # --- Scrollable body ---
        body_wrap = tk.Frame(self._adv_dialog, background=C.BG_PRIMARY)
        body_wrap.pack(fill="both", expand=True, padx=(_s(20), _s(6)),
                       pady=(_s(8), _s(4)))
        self._adv_canvas = tk.Canvas(body_wrap, background=C.BG_PRIMARY,
                                     highlightthickness=0, borderwidth=0)
        self._adv_scroll = ttk.Scrollbar(body_wrap, orient="vertical",
                                         command=self._adv_canvas.yview)
        self._adv_canvas.configure(yscrollcommand=self._adv_scroll.set)
        self._adv_scroll.pack(side="right", fill="y")
        self._adv_canvas.pack(side="left", fill="both", expand=True)
        body = tk.Frame(self._adv_canvas, background=C.BG_PRIMARY)
        self._adv_body = body
        self._adv_body_window = self._adv_canvas.create_window(
            (0, 0), window=body, anchor="nw")
        body.bind("<Configure>", self._on_adv_body_configure)
        self._adv_canvas.bind("<Configure>", self._on_adv_canvas_configure)
        # Wheel events go to the widget under the pointer; the toplevel is in
        # every child's bindtags, so one binding covers the whole dialog.
        self._adv_dialog.bind("<MouseWheel>", self._on_adv_mousewheel)
        self._adv_dialog.bind(
            "<Button-4>", lambda e: self._adv_canvas.yview_scroll(-1, "units"))
        self._adv_dialog.bind(
            "<Button-5>", lambda e: self._adv_canvas.yview_scroll(1, "units"))

        wrap = _s(520)

        def hint(parent, text: str, indent: int = 0, pady=(0, 0),
                 bg: str = C.BG_PRIMARY):
            lbl = tk.Label(parent, text=text, font=self.FONT_SMALL,
                           background=bg, foreground=C.TEXT_TERTIARY,
                           justify="left", anchor="w", wraplength=wrap - indent,
                           borderwidth=0, padx=0)
            lbl.pack(anchor="w", padx=(indent, 0), pady=pady)
            return lbl

        def card(top: int) -> tk.Frame:
            """One card, in the run card's own language: the panel fill, a
            hairline border, and the padding its rows sit in."""
            box = tk.Frame(body, background=C.BG_CARD,
                           highlightbackground=C.BORDER_CARD,
                           highlightcolor=C.BORDER_CARD,
                           highlightthickness=1)
            box.pack(fill="x", pady=(top, 0))
            inner = tk.Frame(box, background=C.BG_CARD,
                             padx=_s(14), pady=_s(12))
            inner.pack(fill="x")
            return inner

        def card_row(parent: tk.Frame, label: str) -> tk.Frame:
            """A labelled row inside a card: the name in the quiet type the
            run card uses for its own labels, the control beside it."""
            row = tk.Frame(parent, background=C.BG_CARD)
            row.pack(fill="x", pady=_s(3))
            tk.Label(row, text=label, font=self.FONT_SMALL,
                     background=C.BG_CARD, foreground=C.TEXT_TERTIARY,
                     width=17, anchor="w", borderwidth=0, padx=0).pack(
                side="left")
            return row

        def collapsed_header(key: str, title: str, preview: str, top: int):
            """One disclosure row: a marker, a bold title, then a contents
            preview.

            The preview names what the closed section holds, so nothing has
            to be opened to be found; _toggle_adv_section hides it while the
            section is open, when the controls themselves are on screen.
            The marker sits in a fixed-width cell the same width as the
            panel indent, so an open section's content lines up under the
            header's own text. Returns the panel frame for the caller to
            fill.
            """
            row = tk.Frame(body, background=C.BG_PRIMARY, cursor="hand2")
            row.pack(anchor="w", fill="x", pady=(top, 0))
            row.columnconfigure(0, minsize=_s(16))
            marker = tk.Label(row, text="▸", font=self.FONT_LABEL_BOLD,
                              background=C.BG_PRIMARY,
                              foreground=C.TEXT_SECONDARY, cursor="hand2",
                              borderwidth=0, padx=0, anchor="w")
            marker.grid(row=0, column=0, sticky="w")
            title_lbl = tk.Label(row, text=title,
                                 font=self.FONT_LABEL_BOLD,
                                 background=C.BG_PRIMARY,
                                 foreground=C.TEXT_SECONDARY, cursor="hand2",
                                 borderwidth=0, padx=0)
            title_lbl.grid(row=0, column=1, sticky="w")
            preview_lbl = tk.Label(row, text="— " + preview,
                                   font=self.FONT_SMALL,
                                   background=C.BG_PRIMARY,
                                   foreground=C.TEXT_TERTIARY,
                                   cursor="hand2", anchor="w",
                                   borderwidth=0, padx=0)
            preview_lbl.grid(row=0, column=2, sticky="w", padx=(_s(6), 0))
            panel = tk.Frame(body, background=C.BG_PRIMARY)
            # Not packed: _toggle_adv_section opens it on demand.
            widgets = (row, marker, title_lbl, preview_lbl)
            for widget in widgets:
                widget.bind("<Button-1>",
                            lambda e: self._toggle_adv_section(key))
                widget.bind("<Enter>", lambda e, ws=widgets: [
                    w.configure(background=C.BG_CARD_ALT) for w in ws])
                widget.bind("<Leave>", lambda e, ws=widgets: [
                    w.configure(background=C.BG_PRIMARY) for w in ws])
            self._adv_sections[key] = (row, marker, preview_lbl, panel)
            return panel

        # ── This computer ──
        # The window's subject: the machine, and what it can be asked to do
        # overnight. What a run does is stated on the card in the main
        # window, and is not repeated here.
        self._adv_sections = {}
        computer = card(_s(10))
        dev_row = card_row(computer, "This computer")
        tk.Label(dev_row, textvariable=self.device_info_var,
                 font=self.FONT_SMALL, background=C.BG_CARD,
                 foreground=C.TEXT_SECONDARY, anchor="w",
                 borderwidth=0, padx=0).pack(side="left")

        check_row = card_row(computer, "Check it works")
        self._selftest_btn = self._make_button(
            check_row, text="▶ Run check", command=self._run_selftest,
            font=self.FONT_SMALL, padx=8, pady=4,
            highlightbackground=C.BG_CARD)
        self._selftest_btn.pack(side="left")
        self._selftest_status = tk.Label(
            check_row, text="", font=self.FONT_SMALL,
            background=C.BG_CARD, foreground=C.TEXT_TERTIARY,
            borderwidth=0, padx=0)
        self._selftest_status.pack(side="left", padx=(_s(8), 0))
        hint(computer, "Transcribes a short sample to confirm this computer "
                       "can do it.", pady=(_s(2), 0), bg=C.BG_CARD)

        tk.Frame(computer, height=1, background=C.BORDER_CARD).pack(
            fill="x", pady=(_s(11), _s(9)))
        self._keep_awake_check = ttk.Checkbutton(
            computer, text="Prevent the computer from sleeping during the run",
            variable=self.prevent_sleep_var, style="Card.TCheckbutton")
        self._keep_awake_check.pack(anchor="w")
        hint(computer, "A batch left running overnight finishes.",
             indent=_s(20), pady=(_s(2), 0), bg=C.BG_CARD)

        # ── Downloaded models ──
        models = card(_s(12))
        md_row = card_row(models, "Downloaded models")
        self._open_model_dir_btn = self._make_button(
            md_row, text="Open model folder",
            command=self._open_model_cache_dir,
            font=self.FONT_SMALL, padx=8, pady=4,
            highlightbackground=C.BG_CARD)
        self._open_model_dir_btn.pack(side="left")
        self._update_model_dir_button_state()
        ToolTip(self._open_model_dir_btn,
                "Open the folder where downloaded transcription models are stored.\n"
                "You can delete models here to free disk space.")
        hint(models, "Language models are kept on this computer. Delete old "
                     "ones there to free disk space.",
             pady=(_s(2), 0), bg=C.BG_CARD)

        # ── Fine-tune (collapsed) ──
        ft_panel = collapsed_header(
            "finetune", "Fine-tune (advanced)",
            "beam size, batch size, silence skipping, sentence context",
            top=_s(22))
        ft_inner = tk.Frame(ft_panel, background=C.BG_PRIMARY)
        ft_inner.pack(fill="x", padx=(_s(16), 0), pady=(_s(4), _s(2)))
        hint(ft_inner, "Changing these makes the run card’s Accuracy "
                       "row read “Custom settings”. “Reset all settings” "
                       "undoes it.",
             pady=(0, _s(6)))
        ft_grid = tk.Frame(ft_inner, background=C.BG_PRIMARY)
        ft_grid.pack(anchor="w", fill="x")
        tk.Label(ft_grid, text="Beam size", font=self.FONT_LABEL,
                 background=C.BG_PRIMARY, foreground=C.TEXT_PRIMARY,
                 borderwidth=0, padx=0).grid(
            row=0, column=0, sticky="w")
        self.beam_entry = ttk.Entry(ft_grid, textvariable=self.beam_size_var,
                                    width=6)
        self.beam_entry.grid(row=1, column=0, sticky="w", pady=(_s(2), 0))
        tk.Label(ft_grid, text="How many readings are compared.\nHigher is "
                               "slower, sometimes better.",
                 font=self.FONT_SMALL, background=C.BG_PRIMARY,
                 foreground=C.TEXT_TERTIARY, justify="left",
                 borderwidth=0, padx=0).grid(
            row=2, column=0, sticky="w", pady=(_s(2), 0))
        tk.Label(ft_grid, text="Batch size", font=self.FONT_LABEL,
                 background=C.BG_PRIMARY, foreground=C.TEXT_PRIMARY,
                 borderwidth=0, padx=0).grid(
            row=0, column=1, sticky="w", padx=(_s(24), 0))
        self.batch_size_entry = ttk.Entry(
            ft_grid, textvariable=self.batch_size_var, width=6)
        self.batch_size_entry.grid(row=1, column=1, sticky="w",
                                   padx=(_s(24), 0), pady=(_s(2), 0))
        tk.Label(ft_grid, text="Enter 0 to let HebrewScribe decide.",
                 font=self.FONT_SMALL, background=C.BG_PRIMARY,
                 foreground=C.TEXT_TERTIARY, justify="left",
                 borderwidth=0, padx=0).grid(
            row=2, column=1, sticky="nw", padx=(_s(24), 0), pady=(_s(2), 0))
        self.vad_check = ttk.Checkbutton(
            ft_inner, text="Skip silent stretches (VAD)",
            variable=self.vad_var)
        self.vad_check.pack(anchor="w", pady=(_s(8), 0))
        hint(ft_inner, "Faster, and usually harmless to keep on.",
             indent=_s(20))
        self.cond_prev_check = ttk.Checkbutton(
            ft_inner, text="Carry context between sentences",
            variable=self.condition_on_previous_text_var)
        self.cond_prev_check.pack(anchor="w", pady=(_s(4), 0))
        hint(ft_inner, "Can improve flow, but may repeat a mistake down "
                       "the page.", indent=_s(20))

        # ── Engine and device (collapsed) ──
        ts_preview = "engine, processing device, precision"
        if sys.platform == "darwin":
            ts_preview = ("engine, processing device, precision, "
                          "speaker ID")
        ts_panel = collapsed_header(
            "trouble", "Engine and device", ts_preview, top=_s(8))
        ts_inner = tk.Frame(ts_panel, background=C.BG_PRIMARY)
        ts_inner.pack(fill="x", padx=(_s(16), 0), pady=(_s(4), 0))
        hint(ts_inner, "Only needed when something isn’t working. Every "
                       "setting here has a safe automatic choice.",
             pady=(0, _s(6)))

        be_row = tk.Frame(ts_inner, background=C.BG_PRIMARY)
        be_row.pack(fill="x")
        tk.Label(be_row, text="Transcription engine", font=self.FONT_LABEL,
                 background=C.BG_PRIMARY, foreground=C.TEXT_PRIMARY,
                 width=18, anchor="w", borderwidth=0, padx=0).pack(side="left")
        self.backend_combo = ttk.Combobox(
            be_row, textvariable=self.backend_var, state="readonly", width=16)
        self.backend_combo.pack(side="left")
        self.backend_combo.bind("<<ComboboxSelected>>",
                                lambda e: self._on_engine_changed())
        hint(ts_inner, "The engine that reads your audio. Change only if "
                       "you installed an alternative.", pady=(0, _s(6)))

        dv_row = tk.Frame(ts_inner, background=C.BG_PRIMARY)
        dv_row.pack(fill="x")
        tk.Label(dv_row, text="Processing device", font=self.FONT_LABEL,
                 background=C.BG_PRIMARY, foreground=C.TEXT_PRIMARY,
                 width=18, anchor="w", borderwidth=0, padx=0).pack(side="left")
        self._device_display_var = tk.StringVar(
            value=self._AUTO_CHOICE_DISPLAY.get(self.device_var.get(),
                                                self.device_var.get()))
        self.device_combo = ttk.Combobox(
            dv_row, textvariable=self._device_display_var, state="readonly",
            values=[self._AUTO_CHOICE_DISPLAY.get(v, v)
                    for v in ("auto", "cpu", "cuda")], width=16)
        self.device_combo.pack(side="left")
        self.device_combo.bind(
            "<<ComboboxSelected>>",
            lambda e: self._on_device_display_changed())
        hint(ts_inner, "Automatic picks the right one for this computer. Switch "
                       "to CPU only if transcription fails.", pady=(0, _s(6)))

        ct_row = tk.Frame(ts_inner, background=C.BG_PRIMARY)
        ct_row.pack(fill="x")
        tk.Label(ct_row, text="Precision", font=self.FONT_LABEL,
                 background=C.BG_PRIMARY, foreground=C.TEXT_PRIMARY,
                 width=18, anchor="w", borderwidth=0, padx=0).pack(side="left")
        self._compute_display_var = tk.StringVar(
            value=self._AUTO_CHOICE_DISPLAY.get(self.compute_type_var.get(),
                                                self.compute_type_var.get()))
        self.compute_combo = ttk.Combobox(
            ct_row, textvariable=self._compute_display_var, state="readonly",
            values=[self._AUTO_CHOICE_DISPLAY.get(v, v)
                    for v in ("auto", "default", "int8", "int8_float16",
                              "float16", "float32")], width=16)
        self.compute_combo.pack(side="left")
        self.compute_combo.bind(
            "<<ComboboxSelected>>",
            lambda e: self._on_compute_display_changed())
        hint(ts_inner, "How the model runs its arithmetic. Automatic picks "
                       "what this computer supports.", pady=(0, _s(6)))

        if sys.platform == "darwin":
            sd_row = tk.Frame(ts_inner, background=C.BG_PRIMARY)
            sd_row.pack(fill="x")
            tk.Label(sd_row, text="Speaker ID device", font=self.FONT_LABEL,
                     background=C.BG_PRIMARY, foreground=C.TEXT_PRIMARY,
                     width=18, anchor="w", borderwidth=0, padx=0).pack(side="left")
            self._diarize_device_display_var = tk.StringVar(
                value=self._DIARIZE_DEVICE_DISPLAY.get(
                    self.diarize_device_var.get(), "Auto (MPS)"))
            self.diarize_device_combo = ttk.Combobox(
                sd_row, textvariable=self._diarize_device_display_var,
                state="readonly",
                values=list(self._DIARIZE_DEVICE_DISPLAY.values()), width=12)
            self.diarize_device_combo.pack(side="left")
            self.diarize_device_combo.bind(
                "<<ComboboxSelected>>",
                lambda e: self._on_diarize_device_display_changed())
            if not _HAS_PYANNOTE:
                self.diarize_device_combo.configure(state="disabled")
            hint(ts_inner, "Where speaker identification runs. Automatic "
                           "is right for this Mac.", pady=(0, _s(4)))
        else:
            # Non-mac platforms have no device choice: the worker's "auto"
            # resolves to CUDA-if-available, else CPU.
            self.diarize_device_combo = None

        # ── Experimental ──
        self._exp_rec_check = ttk.Checkbutton(
            body, text="Enable live recording (experimental)",
            variable=self._experimental_recording_var,
            command=self._update_recording_visibility,
        )
        if not _HAS_SOUNDDEVICE:
            # Ticking it did nothing at all: _update_recording_visibility
            # cannot show a Record button without sounddevice. Disable the
            # control but leave the var alone — clearing it would be written
            # back by save_config_from_ui, silently losing the preference of a
            # user whose sounddevice install is only temporarily broken.
            self._exp_rec_check.configure(state="disabled")
        self._exp_rec_check.pack(anchor="w", pady=(_s(14), 0))
        exp_desc = "Real-time speech-to-text from your microphone."
        if not _HAS_SOUNDDEVICE:
            exp_desc += "\n" + self._install_hint(
                "pip install sounddevice silero-vad faster-whisper")
        hint(body, exp_desc, indent=_s(20), pady=(0, _s(6)))

        # Everything a run reads its options from. A run fixes them, so
        # while one is going they are shown rather than offered.
        self._adv_inputs = self._free_states([
            self._keep_awake_check, self.beam_entry, self.batch_size_entry,
            self.vad_check, self.cond_prev_check, self.backend_combo,
            self.device_combo, self.compute_combo,
            self.diarize_device_combo, self._reset_btn,
        ])
        # The controls one engine reads and another ignores, each beside
        # the run option it sets and the state it is free in.
        self._engine_read_controls = [
            (option, widget, free) for option, (widget, free) in zip(
                ("compute_type", "batch_size", "vad_filter"),
                self._free_states([self.compute_combo, self.batch_size_entry,
                                   self.vad_check]))]

    @staticmethod
    def _free_states(widgets) -> List[tuple]:
        """Pair each control with the state it is free in.

        Read here, where the controls are built, because it is the only
        place that state is certain to be the free one. A list that
        chooses from what it offers is readonly, and a control this
        installation cannot use is disabled — so the run has to hand each
        one back the way it found it, not release them all alike.
        """
        return [(widget, str(widget.cget("state")))
                for widget in widgets if widget is not None]

    def _on_engine_changed(self) -> None:
        """The engine list chose: the models on offer and the controls the
        engine reads both follow it."""
        self.refresh_models()
        self._apply_engine_settings()

    def _apply_engine_settings(self) -> None:
        """Offer a fine-tune control only under an engine that reads it.

        Precision, batch size and silence skipping change how one engine
        transcribes and are ignored by another, and a live control the
        running engine ignores would say otherwise. The one owner of those
        controls' state: the engine list calls here when it is filled and
        whenever it changes, and the run-lock release calls here after it
        hands every control back, so a control the engine does not read is
        never offered — not on the first window, and not when a run ends.
        Disabled, not hidden — the setting stays in view, and why it is
        greyed can be read off the engine beside it. A run holds every
        control, so nothing moves while one is locked.
        """
        controls = getattr(self, "_engine_read_controls", None)
        if not controls or getattr(self, "_run_locked", False):
            return
        name = self.backend_var.get()
        if name not in engines.engine_names():
            return
        reads = engines.engine_named(name).reads
        for option, widget, free in controls:
            try:
                widget.configure(state=free if option in reads else "disabled")
            except tk.TclError:
                pass

    def _update_model_dir_button_state(self) -> None:
        """Own the "Open model folder" button's enabled state.

        Asked again every time the dialog opens, never decided once at build
        time: on a fresh install no cache directory exists yet, and the
        first model download creates one.
        """
        self._set_button_enabled(self._open_model_dir_btn,
                                 get_primary_model_cache_dir() is not None)

    def _select_speed_preset(self, name: str) -> None:
        """Select a speed preset — accuracy menu items land here."""
        self.speed_preset_var.set(name)
        self._apply_speed_preset()

    def _make_chip(self, parent: tk.Frame, key: str, text: str, *,
                   font, background: str) -> tk.Frame:
        """One chip, ready to be placed: the run card builds its five here."""
        tok = tk.Frame(parent, background=background)
        self._fill_chip(tok, key, text, font=font, background=background)
        return tok

    def _fill_chip(self, tok: tk.Frame, key: str, text: str, *,
                   font, background: str) -> None:
        """Lay one chip into *tok*: its phrase, a chevron and the underline.

        The four pieces are kept in ``_chip_parts`` so a caller that only
        restates the value, or greys the chip, can do it without rebuilding.
        """
        _s = self._s
        phrase = tk.Label(tok, text=text, font=font,
                          background=background,
                          foreground=C.ACCENT, cursor="hand2",
                          borderwidth=0, padx=0, pady=0)
        phrase.grid(row=0, column=0, sticky="w")
        # The chevron is drawn, not typed: the triangle glyph renders as a
        # tiny raised mark at this size, and a polygon keeps its shape on
        # every platform.
        chev_w, chev_h = _s(8), _s(5)
        chevron = tk.Canvas(tok, width=chev_w, height=chev_h,
                            background=background, highlightthickness=0,
                            borderwidth=0, cursor="hand2")
        chev_id = chevron.create_polygon(
            0, 0, chev_w, 0, chev_w // 2, chev_h,
            fill=C.ACCENT, outline="")
        chevron.grid(row=0, column=1, padx=(_s(3), 0))
        underline = tk.Frame(tok, background=C.CHIP_UNDERLINE, height=_s(2),
                             cursor="hand2")
        underline.grid(row=1, column=0, columnspan=2, sticky="ew")
        self._chip_widgets[key] = tok
        self._chip_parts[key] = (phrase, chevron, chev_id, underline)

        def hover(on: bool) -> None:
            # A run holds these values; a chip that cannot be pressed must
            # not light up under the cursor as though it could.
            if getattr(self, "_run_locked", False):
                return
            fg = C.ACCENT_PRESS if on else C.ACCENT
            phrase.configure(foreground=fg)
            chevron.itemconfigure(chev_id, fill=fg)
            underline.configure(
                background=C.ACCENT_HOVER if on else C.CHIP_UNDERLINE)

        for widget in (phrase, chevron, underline):
            widget.bind("<Button-1>",
                        lambda e, k=key: self._open_chip_menu(k))
            widget.bind("<Enter>", lambda e: hover(True))
            widget.bind("<Leave>", lambda e: hover(False))

    # --- Chip menus ------------------------------------------------------

    def _open_chip_menu(self, key: str) -> None:
        """Open the small menu of alternatives under a chip."""
        self._close_chip_menu()
        # A run has these settings in hand, wherever the chip is: the
        # settings window opens during one and shows them as fixed.
        if getattr(self, "_run_locked", False):
            return
        # Dictation clears "Identify speakers" and puts it back when it ends,
        # so while it holds that choice the chip that writes it stays shut.
        if key == PLAN_CHIPS["Speakers"] and getattr(
                self, "_recording_locked", False):
            return
        anchor = self._chip_widgets.get(key)
        if anchor is None:
            return
        self._build_chip_menu(key, anchor)

    def _new_chip_menu(self, anchor: tk.Widget) -> tk.Toplevel:
        """The popup window, owned by the window the chip is in.

        The owner comes from the anchor rather than from the app: a popup
        owned by a window that is not on screen is not guaranteed to map.
        """
        return tk.Toplevel(anchor.winfo_toplevel())

    def _build_chip_menu(self, key: str, anchor: tk.Widget) -> None:
        """Place and show one chip's menu under its anchor."""
        _s = self._s
        menu = self._new_chip_menu(anchor)
        menu.withdraw()
        menu.overrideredirect(True)
        try:
            menu.attributes("-topmost", True)
        except tk.TclError:
            pass
        menu.configure(background=C.MENU_BORDER)
        inner = tk.Frame(menu, background=C.BG_ELEVATED)
        inner.pack(fill="both", expand=True, padx=1, pady=1)
        self._chip_menu = menu
        self._chip_menu_inner = inner
        self._chip_menu_key = key
        self._fill_chip_menu(inner, key)
        menu.update_idletasks()
        x = anchor.winfo_rootx()
        y = anchor.winfo_rooty() + anchor.winfo_height() + _s(4)
        w = menu.winfo_reqwidth()
        h = menu.winfo_reqheight()
        scr_w, scr_h = self.winfo_screenwidth(), self.winfo_screenheight()
        x = max(0, min(x, scr_w - w))
        if y + h > scr_h:
            y = max(0, anchor.winfo_rooty() - h - _s(4))
        menu.geometry(f"+{x}+{y}")
        menu.deiconify()
        # With the grab below, a press lands here wherever it happens; a
        # press outside the menu's own rectangle dismisses it.
        menu.bind("<Button-1>", self._on_chip_menu_press, add="+")
        try:
            menu.grab_set()
        except tk.TclError:
            pass
        # Keyboard dismissal is best-effort: an undecorated window is not
        # guaranteed focus on every platform, and click-outside always
        # works.
        try:
            menu.focus_force()
        except tk.TclError:
            pass
        def _dismiss_menu(_event=None) -> str:
            self._close_chip_menu()
            return "break"          # or bind_all's <Escape> also fires

        menu.bind("<Escape>", _dismiss_menu)

    def _close_chip_menu(self) -> None:
        """Dismiss the open chip menu, if any."""
        menu = getattr(self, "_chip_menu", None)
        self._chip_menu = None
        if menu is None:
            return
        try:
            menu.grab_release()
        except tk.TclError:
            pass
        try:
            menu.destroy()
        except tk.TclError:
            pass

    def _on_chip_menu_press(self, event):
        """Close the menu when a press lands outside its rectangle."""
        menu = self._chip_menu
        if menu is None:
            return None
        inside = (menu.winfo_rootx() <= event.x_root
                  < menu.winfo_rootx() + menu.winfo_width()
                  and menu.winfo_rooty() <= event.y_root
                  < menu.winfo_rooty() + menu.winfo_height())
        if not inside:
            self._close_chip_menu()
            return "break"
        return None

    def _pick_from_menu(self, action, value) -> None:
        """Close the menu, then apply a choice — the grab must release
        before the action runs anything that could open a dialog."""
        self._close_chip_menu()
        action(value)

    def _run_from_menu(self, action) -> None:
        """Close the menu, then run a row that opens something of its own."""
        self._close_chip_menu()
        action()

    def _toggle_format_from_menu(self, fmt: str) -> None:
        """Flip one format and refresh the open menu's check marks; the
        menu stays open so several formats can be chosen in one visit."""
        self._toggle_format(fmt)
        if self._chip_menu is None:
            return
        for child in self._chip_menu_inner.winfo_children():
            child.destroy()
        self._fill_chip_menu(self._chip_menu_inner, self._chip_menu_key)

    def _chip_menu_rows(self, key: str) -> list:
        """One chip menu's contents, in the order it shows them.

        A row is (label, trade-off, badge, ticked, action). A bare string is
        a group heading: a chip that answers two questions at once says
        which rows answer which, and a heading is never selectable.

        Every chip builds its menu here, so a row can only offer what the
        chip beside it states. A key with no table offers nothing rather
        than raising: an unbuilt chip must never take a window down.
        """
        rows: list = []

        def offer(table, current, action) -> None:
            for value, label, desc, rec in table:
                rows.append((label, desc, rec, value == current,
                             lambda v=value: self._pick_from_menu(action, v)))

        if key == "plan_accuracy":
            offer(tuple((value, presenter.accuracy_row(value), desc, rec)
                        for value, desc, rec in self._ACCURACY_MENU),
                  self.speed_preset_var.get(), self._select_speed_preset)
        elif key == "plan_language":
            # The language spoken and the language written, under one chip:
            # the row states both, so its menu has to offer both.
            rows.append("Language of the audio")
            offer(self._LANGUAGE_MENU, self.language_var.get(),
                  self._choose_language)
            rows.append("The transcript")
            offer(self._TRANSLATION_MENU, self.task_var.get(),
                  self._choose_translation)
        elif key == "plan_speakers":
            # Without the speaker engine there is nothing to arm, so the menu
            # offers only the run that can actually happen.
            table = self._SPEAKER_LABELS_MENU if _HAS_PYANNOTE \
                else self._SPEAKER_LABELS_MENU[:1]
            offer(table, self._plan_speakers_value(),
                  self._choose_speaker_labels)
        elif key == "plan_formats":
            for value, label, desc in self._FORMATS_MENU:
                rows.append((label, desc, False,
                             bool(self.format_vars[value].get()),
                             lambda v=value:
                             self._toggle_format_from_menu(v)))
        elif key == "plan_save_to":
            # Actions rather than values: a folder is picked in a chooser,
            # and this is the way to the one already chosen. The row names
            # the whole path, which the chip has only room to end with.
            folder = self.output_dir_var.get().strip()
            rows.append("Where the transcripts go")
            rows.append(("Choose another folder…" if folder
                         else "Choose a folder…", "", False, False,
                         lambda: self._run_from_menu(self.choose_output_dir)))
            if folder:
                rows.append(("Open this folder", folder, False, False,
                             lambda: self._run_from_menu(
                                 self.open_output_folder)))
            # What a transcript does to one already on disk is part of where
            # it is saved, so it is settled here rather than in a window of
            # its own.
            rows.append("If a transcript is already there")
            offer(self._OVERWRITE_MENU, bool(self.overwrite_outputs_var.get()),
                  self._choose_overwrite)
        return rows

    def _fill_chip_menu(self, inner: tk.Frame, key: str) -> None:
        """Build one chip menu's contents from its table.

        A rule separates one row from the next, and one group from the next
        — never a heading from the rows it introduces, which belong to it.
        """
        _s = self._s
        tk.Frame(inner, width=_s(330), height=1,
                 background=C.BG_ELEVATED).pack()
        previous_was_heading = True     # nothing above the first entry
        for spec in self._chip_menu_rows(key):
            heading = isinstance(spec, str)
            if not previous_was_heading:
                tk.Frame(inner, background=C.MENU_SEPARATOR, height=1).pack(
                    fill="x")
            if heading:
                self._chip_menu_heading(inner, spec)
            else:
                self._chip_menu_row(inner, *spec)
            previous_was_heading = heading
        if key == "plan_speakers" and not _HAS_PYANNOTE:
            tk.Frame(inner, background=C.MENU_SEPARATOR, height=1).pack(
                fill="x")
            tk.Label(inner, text=self._install_hint(
                         'pip install -e ".[diarization]" from the '
                         'project root'),
                     font=self.FONT_SMALL, background=C.BG_ELEVATED,
                     foreground=C.TEXT_TERTIARY, justify="left", anchor="w",
                     wraplength=_s(300)).pack(
                fill="x", padx=_s(10), pady=_s(6))

    def _chip_menu_heading(self, parent: tk.Frame, text: str) -> None:
        """One group heading inside a chip menu.

        A label rather than a row: it has no check column, no hover and no
        cursor, so nothing about it offers to be picked.
        """
        _s = self._s
        tk.Label(parent, text=text, font=self.FONT_LABEL_BOLD,
                 background=C.BG_ELEVATED, foreground=C.TEXT_TERTIARY,
                 anchor="w", justify="left", borderwidth=0, padx=0).pack(
            fill="x", padx=(_s(10), _s(10)), pady=(_s(9), _s(4)))

    def _chip_menu_row(self, parent: tk.Frame, label: str, desc: str,
                       recommended: bool, current: bool, command) -> None:
        """One menu item: check column, label, badge, trade-off line."""
        _s = self._s
        base_bg = C.CARD_RECOMMENDED_BG if current else C.BG_ELEVATED
        row = tk.Frame(parent, background=base_bg, cursor="hand2")
        row.pack(fill="x")
        row.columnconfigure(1, weight=1)
        bottom = _s(7) if not desc else 0
        tk.Label(row, text="✓" if current else "", width=2,
                 font=self.FONT_LABEL, background=base_bg,
                 foreground=C.ACCENT, cursor="hand2").grid(
            row=0, column=0, sticky="nw", padx=(_s(6), 0),
            pady=(_s(7), bottom))
        line = tk.Frame(row, background=base_bg)
        line.grid(row=0, column=1, sticky="w", pady=(_s(7), bottom))
        tk.Label(line, text=label, font=self.FONT_LABEL_BOLD,
                 background=base_bg, foreground=C.TEXT_PRIMARY,
                 cursor="hand2").pack(side="left")
        if recommended:
            tk.Label(line, text="Recommended", font=self.FONT_SMALL,
                     background=base_bg, foreground=C.ACCENT,
                     cursor="hand2").pack(side="left", padx=(_s(8), 0))
        if desc:
            tk.Label(row, text=desc, font=self.FONT_SMALL,
                     background=base_bg, foreground=C.TEXT_TERTIARY,
                     justify="left", anchor="w", wraplength=_s(280),
                     cursor="hand2").grid(
                row=1, column=1, sticky="w", pady=(0, _s(7)))

        widgets = [row, line] + line.winfo_children() + [
            child for child in row.winfo_children() if child is not line]

        def hover(on: bool) -> None:
            bg = C.BG_CARD_ALT if on and not current else base_bg
            for widget in widgets:
                widget.configure(background=bg)

        for widget in widgets:
            widget.bind("<Button-1>", lambda e: command())
            widget.bind("<Enter>", lambda e: hover(True))
            widget.bind("<Leave>", lambda e: hover(False))

    def _dismiss_advanced_dialog(self) -> None:
        """Close the Settings dialog and any open chip menu with it."""
        self._close_chip_menu()
        self._adv_dialog.withdraw()

    def _toggle_adv_section(self, key: str) -> None:
        """Open or close one on-demand section of the Settings dialog."""
        row, marker, preview_lbl, panel = self._adv_sections[key]
        if panel.winfo_manager():
            panel.pack_forget()
            marker.configure(text="▸")
            preview_lbl.grid()
        else:
            panel.pack(fill="x", after=row)
            marker.configure(text="▾")
            preview_lbl.grid_remove()
        if self._adv_dialog.winfo_viewable():
            self._size_advanced_dialog(recenter=False)

    def _on_adv_body_configure(self, _event) -> None:
        """The body changed size: refresh the scroll range and the bar."""
        self._adv_canvas.configure(scrollregion=self._adv_canvas.bbox("all"))
        self._update_adv_scroll_visibility()

    def _on_adv_canvas_configure(self, event) -> None:
        """The canvas changed size: the body must track its width, or
        fill="x" children stop at their requested size and the column
        looks ragged."""
        self._adv_canvas.itemconfigure(self._adv_body_window,
                                       width=event.width)
        self._update_adv_scroll_visibility()

    def _update_adv_scroll_visibility(self) -> None:
        """Show the scrollbar only while the body overflows the canvas.

        Packing is touched only when the answer changes; that is what
        terminates the <Configure> cascade a re-pack causes. The body's
        labels wrap at a fixed width, so its requested height does not
        depend on the sliver of width the bar takes.
        """
        needed = (self._adv_body.winfo_reqheight()
                  > self._adv_canvas.winfo_height())
        shown = bool(self._adv_scroll.winfo_manager())
        if needed and not shown:
            # Packed before the expanding canvas, or it gets no width.
            self._adv_scroll.pack(side="right", fill="y",
                                  before=self._adv_canvas)
        elif shown and not needed:
            self._adv_scroll.pack_forget()

    def _on_adv_mousewheel(self, event) -> None:
        """Scroll the Settings body. Windows reports the wheel delta in
        multiples of 120; macOS reports small line counts directly."""
        if sys.platform == "darwin":
            step = -event.delta
        else:
            step = -event.delta // 120
        if step:
            self._adv_canvas.yview_scroll(int(step), "units")

    def _reset_to_recommended(self) -> None:
        """Return every transcription choice to a fresh install's values.

        Its reach is wider than the window holding the button: the run
        card's own rows move too, and they move on screen as they are
        written, because the card follows these vars by trace.

        Four choices stay where the user put them. Live recording is a
        feature opt-in rather than a quality setting; the transcription
        engine describes what is installed on this machine; and the
        language and the output folder are facts about the audio and the
        computer, not preferences a default can improve on.
        """
        d = CONFIG_DEFAULTS
        self.speed_preset_var.set(d["last_speed_preset"])
        self._apply_speed_preset()
        self.task_var.set(d["last_task"])
        self.device_var.set(d["last_device"])
        self.compute_type_var.set(d["last_compute_type"])
        if getattr(self, "_device_display_var", None) is not None:
            self._device_display_var.set(
                self._AUTO_CHOICE_DISPLAY.get(d["last_device"],
                                              d["last_device"]))
        if getattr(self, "_compute_display_var", None) is not None:
            self._compute_display_var.set(
                self._AUTO_CHOICE_DISPLAY.get(d["last_compute_type"],
                                              d["last_compute_type"]))
        for fmt, var in self.format_vars.items():
            var.set(fmt in d["last_formats"])
        # The count and the toggle it belongs to are one choice on the card,
        # so they reset together: a count set back to automatic under
        # labelling still switched on is a state nothing offered.
        self.num_speakers_var.set(str(d["last_num_speakers"]))
        self.diarize_var.set(d["last_diarize"])
        self.diarize_device_var.set(d["diarize_device"])
        if getattr(self, "_diarize_device_display_var", None) is not None:
            self._diarize_device_display_var.set(
                self._DIARIZE_DEVICE_DISPLAY[d["diarize_device"]])
        self.overwrite_outputs_var.set(d["overwrite_outputs"])
        self.save_config_from_ui()

    def _size_advanced_dialog(self, recenter: bool) -> None:
        """Fit the Settings dialog to its content, clamped to the screen.

        The body scrolls, so the canvas asks for the body's full height and
        the geometry clamp decides how much of it shows. The position is
        touched only when *recenter* is set; a section toggled on an open
        dialog resizes it in place.
        """
        _s = self._s
        dlg = self._adv_dialog
        dlg.update_idletasks()
        self._adv_canvas.configure(
            width=self._adv_body.winfo_reqwidth(),
            height=self._adv_body.winfo_reqheight())
        dlg.update_idletasks()
        scr_w, scr_h = self.winfo_screenwidth(), self.winfo_screenheight()
        req_w = min(max(_s(620), dlg.winfo_reqwidth()), scr_w - _s(40))
        req_h = min(max(_s(300), dlg.winfo_reqheight()), scr_h - _s(120))
        if not recenter:
            dlg.geometry(f"{req_w}x{req_h}")
            return
        px, py = self.winfo_x(), self.winfo_y()
        x = px + (self.winfo_width() - req_w) // 2
        y = py + (self.winfo_height() - req_h) // 2
        # Clamp to the screen rect (max last, so the title bar always stays
        # reachable) — but only when the parent is on the primary display:
        # Tk reports only the primary monitor's size on Windows, and yanking
        # a dialog from a secondary monitor to x=0 is worse than no clamp.
        if 0 <= px < scr_w and 0 <= py < scr_h:
            x = max(0, min(x, scr_w - req_w))
            y = max(0, min(y, scr_h - req_h))
        dlg.geometry(f"{req_w}x{req_h}+{x}+{y}")

    # A run in progress refuses six different actions. All six report it
    # through here, so the title and the sentence have one definition; the
    # caller supplies only the clause naming what it wanted to do.
    _RUN_BUSY_TITLE = "Transcription in progress"

    def _run_busy_message(self, what: str) -> str:
        """The one sentence every run-in-progress refusal says."""
        return (f"A transcription is running, so {what} Wait for it to "
                "finish, or stop it first.")

    def _notify_run_busy(self, what: str, defer: bool = False) -> None:
        """Explain that a run is in progress and what to do about it.

        *defer* routes the notice through _notify_no_files, which schedules
        the dialog instead of opening it inline. Drag-and-drop needs that —
        a modal opened from the drop handler holds the drag source — and it
        is a delivery detail rather than a reason to write the sentence again.
        """
        message = self._run_busy_message(what)
        if defer:
            self._notify_no_files(message, title=self._RUN_BUSY_TITLE)
        else:
            messagebox.showinfo(self._RUN_BUSY_TITLE, message, parent=self)

    _RECORDING_BUSY_TITLE = "Dictation in progress"

    def _notify_recording_busy(self, what: str) -> None:
        """Explain that dictation holds the microphone, in one wording.

        The sibling of _notify_run_busy, and kept beside it for the same
        reason: a control refused in both states must not invent a second
        sentence for either of them.
        """
        messagebox.showinfo(
            self._RECORDING_BUSY_TITLE,
            f"Dictation is running, so {what} Stop dictation first.",
            parent=self)

    _SELFTEST_BUSY_TITLE = "Computer check in progress"

    def _notify_selftest_busy(self, what: str) -> None:
        """Explain that the computer check has the engine, in one wording.

        The third of the busy states, written like the other two: the caller
        supplies only the clause naming what it wanted to do.
        """
        messagebox.showinfo(
            self._SELFTEST_BUSY_TITLE,
            f"The computer check is running, so {what} Wait for it to "
            "finish.",
            parent=self)

    def _open_advanced_dialog(self) -> None:
        """Show the Settings dialog sized to its content, centered on parent.

        It opens during a run: a user who wants to see what is running
        should not be turned away. What the run took, it keeps — the window
        says so and shows those values rather than offering them.
        """
        # Dictation holds the microphone and a loaded model of its own, and
        # the engine and device choices in here are read when it starts.
        if self._recording_active():
            self._notify_recording_busy("the settings can't be changed.")
            return
        # A model may have been downloaded since the dialog was built.
        self._update_model_dir_button_state()
        # Sized and placed while still hidden: a window shown first and
        # moved after appears for a frame where the window manager put it.
        self._size_advanced_dialog(recenter=True)
        self._adv_dialog.deiconify()
        self._adv_dialog.lift()
        self._adv_dialog.focus_set()

    def _open_model_cache_dir(self) -> None:
        """Open the model cache directory in the OS file manager."""
        cache_dir = get_primary_model_cache_dir()
        if cache_dir is not None:
            try:
                _open_path(cache_dir)
            except Exception:
                logger.warning("Failed to open model cache dir: %s", cache_dir, exc_info=True)

    # --- Self-test -----------------------------------------------------------

    class _SelfTestHost:
        """Minimal ProgressHost that keeps self-test events out of the main UI.

        Queue rows, progress bars and the preview belong to a transcription run,
        so those events are dropped. Events describing the current step are kept
        in a single slot for the poller to read, which is what makes the initial
        model download visible.

        Only the most recent step is held: the poller samples at a fixed
        interval, and one attribute assignment carries it between threads.
        """
        def __init__(self) -> None:
            self.event_queue: queue.Queue = queue.Queue()
            self.pause_event = threading.Event()
            self.pause_event.set()
            self.stop_requested = False
            self.cancel_requested = False
            self.status_text: str = ""

        def post_event(self, kind: str, **payload: object) -> None:
            if kind == "selftest_progress":
                self.status_text = presenter.selftest_step(
                    str(payload.get("step") or ""))
            elif kind == "download_progress":
                pct = download_percent(payload.get("downloaded"),
                                       payload.get("total"))
                self.status_text = (
                    "Downloading test model\u2026" if pct is None
                    else f"Downloading test model\u2026 {pct:.0f}%")
            elif kind == "download_done":
                # Loading the model is the long part of a first run, so the
                # line names it rather than resting on a finished download.
                self.status_text = "Loading model\u2026"

    def _run_selftest(self) -> None:
        """Launch the self-test on a background thread."""
        if self._run_active():
            self._notify_run_busy("the self-test can't start.")
            return
        # It loads a second engine and transcribes on the same device the
        # recorder is already using, which stalls the live transcript.
        if self._recording_active():
            self._notify_recording_busy("the check can't start.")
            return
        # The button is disabled and reads "Checking..." for as long as one
        # runs, but the state is what refuses the second engine — the same
        # rule Start and Record follow.
        if self._selftest_active():
            return

        self._selftest_btn.configure(state="disabled", text="\u231b Checking\u2026")
        self._selftest_status.configure(
            text=f"Running {SELFTEST_CHECK_COUNT} checks\u2026",
            foreground=C.TEXT_TERTIARY)
        # Held on the app so the poller can read the current step from it.
        self._selftest_host = self._SelfTestHost()
        # The Tk vars are read here, on the main thread — a variable read
        # from the worker thread races the Tk main loop.
        self._selftest_thread = threading.Thread(
            target=self._selftest_worker, daemon=True,
            args=(self.backend_var.get(), self.device_var.get(),
                  self.compute_type_var.get(),
                  self.output_dir_var.get().strip()))
        self._selftest_thread.start()
        self._poll_selftest()

    def _selftest_worker(self, backend: str, device: str,
                         compute_type: str, output_dir: str) -> None:
        """Background thread: run the self-test and store the result."""
        self._selftest_result: Optional[SelfTestResult] = None
        self._selftest_result = run_selftest(
            self._selftest_host,
            backend=backend,
            device=device,
            compute_type=compute_type,
            output_dir=output_dir,
        )

    def _poll_selftest(self) -> None:
        """Poll for self-test progress and completion from the main thread."""
        if self._selftest_thread and self._selftest_thread.is_alive():
            host = getattr(self, "_selftest_host", None)
            step = getattr(host, "status_text", "") if host is not None else ""
            if step:
                self._selftest_status.configure(text=step,
                                                foreground=C.TEXT_TERTIARY)
            self._selftest_poll_id = self.after(200, self._poll_selftest)
            return
        # Done — restore button
        self._selftest_btn.configure(state="normal", text="\u25b6 Run check")
        result = getattr(self, "_selftest_result", None)
        if result is None:
            # No report to open. An earlier run's is still bound here, and
            # it describes a computer state that has since changed, so the
            # line stops offering it as well as saying what happened.
            self._selftest_status.configure(text="Error",
                                            foreground=C.LOG_FAIL_FG,
                                            cursor="")
            self._selftest_status.unbind("<Button-1>")
            return
        # ok, fail and warn all ran, so they make up the total; a warning
        # is not a pass and is named separately. A skipped check never ran
        # — speaker identification on an install without it, or a run the
        # user cancelled — so it stays out of the total, which would
        # otherwise read a healthy machine as 6/7. The counts come from
        # the emitted records, since a fatal error ends the run before
        # every check reports.
        passed_count = sum(1 for c in result.checks if c.status == "ok")
        warn_count = sum(1 for c in result.checks if c.status == "warn")
        skipped_count = sum(1 for c in result.checks if c.status == "skip")
        total_checks = sum(1 for c in result.checks
                           if c.status in ("ok", "fail", "warn"))
        parts = [f"{passed_count}/{total_checks} passed"]
        if warn_count:
            parts.append(plural(warn_count, "warning"))
        if skipped_count:
            parts.append(f"{skipped_count} skipped")
        summary = ", ".join(parts)
        if result.passed:
            self._selftest_status.configure(
                text=f"{summary} ({result.elapsed:.1f}s)",
                foreground=C.LOG_PASS_FG, cursor="hand2")
        else:
            self._selftest_status.configure(
                text=f"{summary} \u2014 see details",
                foreground=C.LOG_FAIL_FG, cursor="hand2")
            # Auto-open detail dialog on failure
            self._show_selftest_result(result)
        # Make status clickable to (re-)view details
        self._selftest_status.bind(
            "<Button-1>", lambda e: self._show_selftest_result(result))

    def _show_selftest_result(self, result: SelfTestResult) -> None:
        """Show a dialog with the full self-test report."""
        dlg = tk.Toplevel(self)
        dlg.withdraw()
        title = "Check passed" if result.passed else "Check failed"
        dlg.title(title)
        dlg.resizable(True, True)
        dlg.configure(background=C.BG_PRIMARY)
        dlg.transient(self._adv_dialog)
        if self._icon_path:
            dlg.iconbitmap(self._icon_path)

        frame = ttk.Frame(dlg, padding=16)
        frame.pack(fill="both", expand=True)

        color = C.LOG_PASS_FG if result.passed else C.LOG_FAIL_FG
        ttk.Label(frame, text=title, font=self.FONT_SECTION,
                  foreground=color).pack(anchor="w")

        # Explicit width/height: an unbounded Text requests 24 rows, which would
        # push the Close button past the bottom of the dialog.
        text = tk.Text(frame, wrap="word", font=self.FONT_SMALL,
                       background=C.BG_CARD, foreground=C.TEXT_HEADING,
                       relief="flat", borderwidth=0, padx=8, pady=8,
                       width=64, height=14)
        text.pack(fill="both", expand=True, pady=(8, 0))
        report = presenter.selftest_report(result.checks, result.passed,
                                           result.elapsed)
        if result.error:
            report += f"\n\nDetails:\n{result.error}"
        text.insert("1.0", report)
        text.configure(state="disabled")

        self._bind_dialog_dismiss(dlg, dlg.destroy)
        self._make_button(frame, text="Close",
                          command=dlg.destroy).pack(anchor="e", pady=(8, 0))

        # Size to content, centered on the Advanced dialog, clamped to the
        # primary screen (Tk can't see other monitors' bounds on Windows).
        # It reaches the screen once it has that geometry, never before.
        dlg.update_idletasks()
        scr_w, scr_h = self.winfo_screenwidth(), self.winfo_screenheight()
        w = min(max(self._s(480), dlg.winfo_reqwidth()), scr_w - self._s(40))
        h = min(dlg.winfo_reqheight(), scr_h - self._s(80))
        parent = self._adv_dialog
        x = parent.winfo_x() + (parent.winfo_width() - w) // 2
        y = parent.winfo_y() + (parent.winfo_height() - h) // 2
        if 0 <= parent.winfo_x() < scr_w and 0 <= parent.winfo_y() < scr_h:
            x = max(0, min(x, scr_w - w))
            y = max(0, min(y, scr_h - h))
        dlg.geometry(f"{w}x{h}+{x}+{y}")
        dlg.deiconify()
        dlg.focus_set()

    def _show_stats(self) -> None:
        """Reveal the run details panel (hidden until first run). Hides idle/recording panels."""
        self._hide_plan_card()
        if self._recording_panel.winfo_manager():
            self._recording_panel.pack_forget()
            self._restore_pre_recording_sash()
        if not self._run_details_frame.winfo_manager():
            self._run_details_frame.pack(fill="both", expand=True)

    @staticmethod
    def _bidi_display(text: str, rtl: bool) -> str:
        """Wrap each line in RLM marks for display when the text is RTL.

        Tk resolves neutral characters (. , ! ? …) by the PARAGRAPH direction,
        which is always LTR — so a sentence-final period on a Hebrew line
        rendered on the wrong (right) side. Surrounding RLMs make trailing/
        leading neutrals resolve as RTL. Display-only: Copy/Save strip them.
        """
        if not rtl:
            return text
        rlm = chr(0x200F)  # RIGHT-TO-LEFT MARK (invisible)
        return "\n".join(
            rlm + line + rlm if line.strip() else line
            for line in text.split("\n"))

    def _widen_for_recording(self) -> None:
        """Give the dictation panel real width: the default split favors the
        queue and left the live transcript a hard-to-read ~20% column."""
        try:
            total = self._paned.winfo_width()
            cur = self._paned.sashpos(0)
            if total > 50 and (total - cur) < int(total * 0.42):
                self._pre_recording_sash = cur
                self._set_panel_ratio(0.55)
            else:
                self._pre_recording_sash = None
        except Exception:
            self._pre_recording_sash = None

    def _restore_pre_recording_sash(self) -> None:
        """Undo the sash widening done for the dictation panel — but only if
        the sash is still where recording put it (never clobber a user drag)."""
        prev = getattr(self, "_pre_recording_sash", None)
        self._pre_recording_sash = None
        if prev is None:
            return
        try:
            total = self._paned.winfo_width()
            # Against the position dictation actually reached, not the one
            # it asked for: the clamp rewrites the request on a narrow
            # window, and comparing with the request never matched there.
            widened = self._clamp_sash(int(total * 0.55), total)
            if total > 50 and abs(self._paned.sashpos(0) - widened) <= self._s(24):
                self._paned.sashpos(0, prev)
                self._reposition_grip()
        except Exception:
            pass

    def _show_result_card(self, done: int, failed_paths: List[str],
                          ended_early: bool, cancelled: bool = False) -> None:
        """Put the run's outcome where the run card was.

        The plan card follows it, so a further Start is beside the plan it
        would run; the amber strip appears only when a file did not work.
        """
        not_started = self._count_by_status()[QUEUED]
        rows = dict(self._plan_row_values())
        self._result_headline_var.set(
            presenter.result_headline(done, ended_early, cancelled))
        self._result_detail_var.set(presenter.result_detail(
            rows.get("Save to", ""), rows.get("Save as", ""), not_started,
            self._output_is_beside_audio(), done,
            ran_for=presenter.duration_words(self._last_job_wall)
            if self._last_job_wall > 0 else None,
            audio_done=presenter.duration_words(self._batch_audio_done)
            if self._batch_audio_done > 0 else None))
        self._result_show_btn.config(
            text=f"  {presenter.result_show_button(done)}  ")
        # A run that wrote nothing has no folder to offer: the button is
        # withheld, never shown dead beside a headline that explains it.
        if done > 0:
            self._result_show_btn.grid()
            self._set_button_enabled(self._result_show_btn, True)
        else:
            self._result_show_btn.grid_remove()
        # A run the user ended is not a fault, so its edge is quieter than
        # the text grey the rest of the window uses for words.
        edge = (self.CLR_SUCCESS_FG if done and not ended_early
                else C.STATUS_STOPPED_RAIL)
        self._result_card_edge.configure(background=edge)
        self._hide_run_card()
        if not self._result_card_edge.winfo_manager():
            self._result_card_edge.pack(
                fill="x", pady=(0, self._s(8)),
                **self._pane_position(before=self._plan_card))
        self._refresh_failure_strip(failed_paths)
        # The pane now leads with what the run produced, so its line says so.
        # The denominator is every file the run covered: what it finished,
        # what failed, what it was stopped part-way through, and what it
        # never reached.
        counts = self._count_by_status()
        covered = (counts[DONE] + counts[FAILED] + counts[CANCELLED]
                   + counts[RUNNING] + not_started)
        self._outcome_subtitle = presenter.outcome_subtitle(
            done, max(covered, done))
        self._run_subtitle.configure(text=self._outcome_subtitle)
        self._refresh_queue_subtitle()
        self._keep_a_transcript_on_screen()

    def _last_transcript_path(self) -> Optional[str]:
        """The last file in the queue that produced any text."""
        for path_str in reversed(self.file_paths):
            if self.file_previews.get(path_str):
                return path_str
        return None

    def _mark_run_transcript_read(self) -> None:
        """The row whose transcript the pane kept at run end says so.

        A run that ends with its own stream on screen leaves the pane
        showing that file's text; the row takes the Reading word and its
        colour, exactly as if the user had opened it.
        """
        path = self._last_finished_file_path
        if (self._reading_path is None and self._preview_has_content
                and path and self.file_previews.get(path)
                and not self._run_active()):
            self._reading_path = path
            self.set_tree_row(path)
        # At rest the transcript is for reading, and reading starts at
        # the top — on a line boundary, where the live stream's follow
        # could have parked the view anywhere.
        try:
            if self._preview_has_content:
                self.preview_text.yview_moveto(0.0)
        except tk.TclError:
            pass

    def _keep_a_transcript_on_screen(self) -> None:
        """End a run on text, not on a blank panel.

        A run whose last file could not be transcribed leaves the panel
        empty — it was cleared for a file that then wrote nothing — and the
        text the run did produce is what a returning user came back for.
        """
        if self._preview_has_content:
            return
        last = self._last_transcript_path()
        if last is not None:
            self._open_transcript(last)

    def _refresh_failure_strip(self, failed_paths: List[str]) -> None:
        """Name what did not work — and take the strip down when nothing did.

        The strip names files by row, so removing the row it names has to
        reach it too, or it keeps offering a retry for a file the queue no
        longer holds.
        """
        self._failure_strip_var.set(presenter.failure_strip(
            [Path(p).name for p in failed_paths]))
        if failed_paths:
            if not self._failure_strip_edge.winfo_manager():
                self._failure_strip_edge.pack(
                    fill="x", pady=(0, self._s(8)),
                    **self._pane_position(before=self._plan_card))
        elif self._failure_strip_edge.winfo_manager():
            self._failure_strip_edge.pack_forget()

    def _show_run_error(self, message: str) -> None:
        """State why the run stopped, above the plan that would run it again.

        The one place the reason is readable when the run never reached a
        file: no row carries an error, and a focused window is told the run
        ended without being told what ended it.
        """
        self._run_error_var.set(presenter.run_error_strip(message))
        if not self._run_error_edge.winfo_manager():
            self._run_error_edge.pack(
                fill="x", pady=(0, self._s(8)),
                **self._pane_position(before=self._plan_card))

    def _hide_result_card(self) -> None:
        """Take the last run's outcome down."""
        for widget in (self._result_card_edge, self._failure_strip_edge,
                       self._run_error_edge):
            if widget.winfo_manager():
                widget.pack_forget()

    def _show_run_card(self) -> None:
        """Put the running file's card back above the transcript."""
        if not self._run_card_edge.winfo_manager():
            self._run_card_edge.pack(fill="x", pady=(0, self._s(8)),
                                     before=self._text_panel)

    def _hide_run_card(self) -> None:
        """Take it down — however the run ended, it is no longer running."""
        if self._run_card_edge.winfo_manager():
            self._run_card_edge.pack_forget()

    def _pane_position(self, before) -> dict:
        """Pack *before* that widget when it is on screen, else at the end."""
        if before is not None and before.winfo_manager():
            return {"before": before}
        if self._run_details_frame.winfo_manager():
            return {"before": self._run_details_frame}
        return {}

    def _show_run_outputs(self) -> None:
        """Show the transcripts this run produced in the folder they went to.

        Anchored on the file this run finished last, because the queue
        outlives a run: rows from an earlier one keep the transcripts they
        wrote, and "Save to" can have been changed between the two. The
        card names one folder, and this is the run whose folder that is.
        """
        last = self._last_finished_file_path
        if last and self.file_outputs.get(last):
            self._show_transcripts(last)
            return
        self.open_output_folder()

    def _hide_plan_card(self) -> None:
        """Take the plan card down — the run itself is what the pane shows.

        The line above the pane describes what the pane is showing, so it
        stops describing a plan and starts naming the file in hand.
        """
        if self._plan_card.winfo_manager():
            self._plan_card.pack_forget()
        self._refresh_run_subtitle()

    def _refresh_run_subtitle(self) -> None:
        """Name the file the run is on, above the card that draws it."""
        name = self._current_file_path
        if not name:
            # Before the first file the run is still what the plan line
            # described; blanking the header for the model load reads as
            # the window losing its place.
            self._run_subtitle.configure(
                text=self._plan_subtitle() if self._run_active() else "")
            return
        self._run_subtitle.configure(text=presenter.run_subtitle(
            self._current_file_idx, self._current_file_total,
            Path(name).name))

    def _show_plan_card(self) -> None:
        """Put the plan card back and state what a Start would take on.

        The card is on screen whenever Start can be pressed, so a returning
        user reads the plan beside the button. It goes above the dictation
        pane where that is still open, so the plan leads the panel and the
        dictated text keeps the rest of it.
        """
        if not self._plan_card.winfo_manager():
            self._plan_card.pack(fill="x",
                                 **self._pane_position(self._recording_panel))
        self._refresh_plan_card()

    def _refresh_plan_card(self) -> None:
        """Re-read every setting the plan card states.

        Only while the card is on screen. A run hides it and still posts
        progress every few seconds, and `_show_plan_card` refreshes on the
        way back — so nothing is composed for labels nobody can read.
        """
        if not hasattr(self, "_plan_readiness_label"):
            return
        if not self._plan_card.winfo_manager():
            return
        for key, value in self._plan_row_values():
            parts = self._chip_parts.get(PLAN_CHIPS[key])
            if parts is not None:
                parts[0].configure(text=value)
        # Whatever holds Start back is what the line beside it says. A model
        # still to be downloaded does not hold Start back, so it is the line
        # only while nothing else does — and the green is for the one state
        # where a press would run: nothing blocking, and the model in hand.
        blocking = self.readiness_var.get()
        self._plan_readiness_label.configure(
            text=blocking or self._plan_readiness_line(),
            foreground=self.CLR_SUCCESS_FG
            if not blocking and self._model_is_ready() else C.TEXT_SECONDARY)
        # The line describes what the pane leads with. While the result card
        # is up that is the run just finished, not the next one — and
        # dictation writes its own line over both, so the run's line is put
        # back rather than merely left alone.
        self._run_subtitle.configure(
            text=self._outcome_subtitle
            if self._result_card_edge.winfo_manager()
            else self._plan_subtitle())

    def _init_panel_ratio_once(self, _event=None) -> None:
        """One-shot: set the 60/40 split as soon as the paned window has
        real width (a plain <Map> can fire while width is still 1).

        The one time the app positions the sash. The split held through
        every state: what the user watches during a run is a column of
        text, which does not read better for being wider, and a queue that
        narrows mid-run is what makes its column budget a moving target.
        """
        if self._panel_ratio_initialized or self._paned.winfo_width() <= 50:
            return
        self._panel_ratio_initialized = True
        self._set_panel_ratio(0.6)

    def _clamp_sash(self, sash_x: int, total: int) -> int:
        """Keep both panes usable: the queue toolbar (buttons + reorder
        cluster) needs ~600px before controls collide, and the run panel
        needs room to breathe."""
        return max(self._s(600), min(sash_x, total - self._s(360)))

    def _set_panel_ratio(self, left_pct: float) -> None:
        """Set the paned window sash position as a percentage for the left pane."""
        try:
            total = self._paned.winfo_width()
            if total < 50:
                return  # window not yet mapped
            sash_x = self._clamp_sash(int(total * left_pct), total)
            self._paned.sashpos(0, sash_x)
            self._reposition_grip()
        except Exception:
            pass  # sash not yet available

    # --- Sash pill grip (panel splitter affordance) ---

    def _build_sash_grip(self) -> None:
        """Create a small pill-shaped grip indicator centered on the paned sash.

        Apple Split View pattern: invisible seam, floating capsule grip,
        cursor change on hover.  The pill is drawn as a single Canvas line
        with round capstyle (produces a perfect capsule with zero polygon math).
        """
        _s = self._s

        self._grip_w = _s(8)   # cached for fast reposition
        self._grip_h = _s(32)
        self._grip_heading_offset = _s(20)
        self._grip_canvas = tk.Canvas(
            self._paned, width=self._grip_w, height=self._grip_h,
            background=C.BG_PRIMARY, highlightthickness=0, borderwidth=0,
            takefocus=0,  # prevent tab-navigation focus ring
        )
        self._drag_paned_x0 = 0  # initialise; set properly on Button-1
        # Draw pill: vertical line with round caps
        cx = self._grip_w // 2
        pad_y = _s(4)  # inset from canvas top/bottom
        self._grip_pill_id = self._grip_canvas.create_line(
            cx, pad_y, cx, self._grip_h - pad_y,
            fill=C.SASH_GRIP, width=_s(3), capstyle="round",
        )

        # Hover feedback
        self._grip_canvas.bind("<Enter>", self._on_grip_enter)
        self._grip_canvas.bind("<Leave>", self._on_grip_leave)

        # Drag forwarding: clicks on the pill must drag the sash
        self._grip_canvas.bind("<Button-1>", self._on_grip_press)
        self._grip_canvas.bind("<B1-Motion>", self._on_grip_drag)
        self._grip_canvas.bind("<ButtonRelease-1>", self._on_grip_release)

        # Reposition on every layout change, synchronously: the method is five
        # cheap tkinter reads plus one place() call, and deferring it with
        # after_idle would leave the pill behind during a continuous resize,
        # where the event loop never goes idle until the drag stops.
        self._paned.bind("<Configure>", lambda e: self._reposition_grip(), add="+")

        # Initial position (deferred — geometry not yet computed at build time)
        self.after(100, self._reposition_grip)

    def _reposition_grip(self) -> None:
        """Move the pill grip Canvas to sit centered on the current sash position.

        Called synchronously on every <Configure> and after sash moves.
        Uses cached grip dimensions to keep the call as cheap as possible.
        """
        try:
            sash_x = self._paned.sashpos(0)
            paned_h = self._paned.winfo_height()
            if paned_h < 50:
                return  # window minimised or not yet mapped
            # Offset downward by half the heading area so the pill
            # centers on the content zone, not the full panel height.
            y = (paned_h - self._grip_h) // 2 + self._grip_heading_offset
            # Clamp to keep pill within the paned area
            y = max(0, min(y, paned_h - self._grip_h))
            # Centred in the visual gutter, not on the sash line: the
            # gutter is the sash plus the two panes' unequal paddings
            # (8 left, 12 right), so its centre sits right of the sash.
            gutter_mid = sash_x + (self._s(8) + self._s(12)
                                   - self._s(8)) // 2
            self._grip_canvas.place(
                in_=self._paned,
                x=gutter_mid - self._grip_w // 2,
                y=y,
            )
        except Exception:
            pass  # sash or widget not yet available

    def _set_sash_colour(self, colour: str) -> None:
        """Tint the pill with the run, as the run card's rail is tinted.

        Held as well as painted: the pointer leaving the pill puts this
        colour back rather than the resting grey, so a hover mid-run does
        not quietly end the tint.
        """
        self._sash_colour = colour
        try:
            self._grip_canvas.itemconfigure(self._grip_pill_id, fill=colour)
        except (AttributeError, tk.TclError):
            logger.debug("Could not colour the sash pill", exc_info=True)

    def _on_grip_enter(self, _event) -> None:
        self._grip_canvas.configure(background=C.SASH_BG_HOVER, cursor="sb_h_double_arrow")
        self._grip_canvas.itemconfigure(self._grip_pill_id, fill=C.SASH_GRIP_HOVER)

    def _on_grip_leave(self, _event) -> None:
        self._grip_canvas.configure(background=C.BG_PRIMARY, cursor="")
        self._grip_canvas.itemconfigure(
            self._grip_pill_id,
            fill=getattr(self, "_sash_colour", C.SASH_GRIP))

    def _on_grip_press(self, event) -> None:
        """Cache paned x-origin at drag start for smooth tracking."""
        self._drag_paned_x0 = self._paned.winfo_rootx()

    def _on_grip_drag(self, event) -> None:
        """Forward drag from the pill Canvas to the PanedWindow sash."""
        x = event.x_root - self._drag_paned_x0
        x = self._clamp_sash(x, self._paned.winfo_width())
        self._paned.sashpos(0, x)
        self._reposition_grip()

    def _on_grip_release(self, _event) -> None:
        self._reposition_grip()

    # --- Speed presets ---------------------------------------------------

    # The engine values per preset live in core/settings.py, beside the
    # defaults they seed; only the wording below is the dialog's own.
    SPEED_PRESETS = ENGINE_SPEED_PRESETS

    # --- The chip layer ---------------------------------------------------
    # Every everyday choice is a chip on the run card: the row states the
    # setting and the chip opens a menu of the alternatives. The tk
    # variables stay the single model — a chip is a view over them,
    # restated by traces, so Reset and the Fine-tune interplay work exactly
    # as they do for any other control.

    # Menu tables: (value, label, trade-off, recommended). The recommended
    # badge marks the shipped default from CONFIG_DEFAULTS.
    # Best transcript first, quickest last: the menu opens on the choice most
    # runs should make, and reads down towards the compromise. Accuracy is
    # the exception with no label of its own — its rows read as the card's
    # own Accuracy row does, composed by the presenter, so the two cannot
    # drift apart.
    _ACCURACY_MENU = (
        ("quality", "The best transcript it can produce. Slower.", True),
        ("balanced", "Good accuracy at a sensible speed.", False),
        ("fast", "Quickest results, rougher text. Good for drafts and very "
         "long recordings.", False),
    )

    _FORMATS_MENU = (
        ("txt", "Text document (.txt)",
         "The transcript as plain text — opens in Word and any editor."),
        ("srt", "Subtitles (.srt)",
         "Captions for video players and YouTube."),
        ("json", "Data file (.json)",
         "Text with exact timestamps, for technical use."),
    )

    _TRANSLATION_MENU = (
        ("transcribe", "Keep the spoken language",
         "The transcript stays in the language you hear.", True),
        ("translate", "Translate the transcript to English",
         "English comes out, whatever language is spoken.", False),
    )

    _OVERWRITE_MENU = (
        (False, "Keep both copies",
         "A transcript that would land on an existing file is saved under "
         "a new name; nothing is lost.", True),
        (True, "Replace the old one",
         "The old transcript is deleted, not moved to the Recycle Bin.",
         False),
    )

    # The value the Speakers menu carries for a run that labels nobody. Not
    # a count, because it is not one: it is the choice that makes every
    # count below it moot.
    _SPEAKERS_OFF = "off"

    # The plan card's Speakers chip: whether the run labels who is speaking,
    # and how many voices it should expect. One menu rather than two,
    # because a count means nothing until labelling is on — picking a count
    # arms it. Its labels are the card's own words, so the ticked row reads
    # exactly as the chip above it.
    _SPEAKER_LABELS_MENU = tuple(
        [(_SPEAKERS_OFF, presenter.speakers_row(False),
          "One transcript with no speaker separation. Select this for a "
          "quicker run.", True),
         ("0", presenter.speakers_row(True),
          "HebrewScribe counts the speakers and labels them "
          "automatically.", False)]
        + [(str(n), presenter.speakers_row(True, n), "", False)
           for n in range(1, 11)])

    # The plan card's Language chip. A language is a fact about the audio
    # rather than a preference, so no row carries a recommended badge.
    _LANGUAGE_MENU = tuple(
        (code, LANGUAGE_DISPLAY.get(code, code), "", False)
        for code in LANGUAGE_OPTIONS)

    @classmethod
    def _speakers_within_menu(cls, value) -> str:
        """A saved speaker count, as a string this app can work with.

        Only a value that means nothing — not a number, or negative — comes
        back as automatic counting. A number above what the menu lists is
        kept: an earlier version took this as free text, the pipeline accepts
        any count, and someone who set 12 for a twelve-person meeting meant
        it. The menu must not claim "Automatic" underneath a chip that
        says twelve, so it ticks nothing when the value is not one of its
        own.
        """
        try:
            n = int(str(value).strip())
        except (ValueError, TypeError):
            return "0"
        return str(n) if n > 0 else "0"

    def _choose_language(self, code: str) -> None:
        """Language menu items land here.

        Goes through the display var so the plan card's chip and the language
        control take one route: the reverse lookup that follows keeps the two
        readings of the language from drifting apart.
        """
        self._lang_display_var.set(LANGUAGE_DISPLAY.get(code, code))
        self._on_language_display_changed()

    def _plan_speakers_value(self) -> str:
        """The Speakers row the plan card's chip stands on.

        Read through _speakers_within_menu, so a stored count the menu does
        not list leaves every row unticked rather than ticking a number the
        chip does not say.
        """
        if not self.diarize_var.get():
            return self._SPEAKERS_OFF
        return self._speakers_within_menu(self.num_speakers_var.get())

    def _choose_speaker_labels(self, value: str) -> None:
        """The plan card's Speakers menu items land here.

        One menu drives both the toggle a run reads and the count it passes
        on, and the count is written first, so the trace that redraws the
        card sees the whole choice at once.
        """
        if value == self._SPEAKERS_OFF:
            self.diarize_var.set(False)
            return
        self.num_speakers_var.set(value)
        self.diarize_var.set(True)

    def _choose_translation(self, value: str) -> None:
        """Translation menu items land here."""
        self.task_var.set(value)

    def _choose_overwrite(self, value: bool) -> None:
        """Overwrite menu items land here; saved immediately because the
        choice affects what a run does to files already on disk."""
        self.overwrite_outputs_var.set(value)
        self.save_config_from_ui()

    def _toggle_format(self, fmt: str) -> None:
        """Format menu check items land here."""
        var = self.format_vars[fmt]
        var.set(not var.get())

    _DIARIZE_DEVICE_DISPLAY = {"auto": "Auto (MPS)", "cpu": "CPU"}

    # The automatic choice, in the dialog's words. Only "auto" carries a
    # friendly name; the technical values (cpu, cuda, int8, ...) are shown
    # as they are stored.
    _AUTO_CHOICE_DISPLAY = {"auto": "Automatic"}

    @staticmethod
    def _install_hint(pip_line: str, frozen: Optional[bool] = None) -> str:
        """The availability line under a control whose engine is absent.

        An installer build has no project to run pip from, so it gets a plain
        sentence; a source install gets the real command.
        """
        if frozen is None:
            frozen = bool(getattr(sys, "frozen", False))
        if frozen:
            return "Not included in this installation."
        return "Requires: " + pip_line

    @staticmethod
    def _diarize_enabled_initial(config_value: object,
                                 engine_available: bool) -> bool:
        """Initial diarize-checkbox state: the saved preference, forced off
        when the engine is absent (a stale saved True must never yield a
        checked-but-hidden checkbox that blocks Start via readiness)."""
        return bool(config_value) and engine_available

    def _on_diarize_device_display_changed(self) -> None:
        """Translate the device display name back to its config code."""
        display = self._diarize_device_display_var.get()
        for code, name in self._DIARIZE_DEVICE_DISPLAY.items():
            if name == display:
                self.diarize_device_var.set(code)
                break

    def _on_device_display_changed(self) -> None:
        """Translate the device display name back to its config code."""
        display = self._device_display_var.get()
        for code, name in self._AUTO_CHOICE_DISPLAY.items():
            if name == display:
                self.device_var.set(code)
                return
        self.device_var.set(display)

    def _on_compute_display_changed(self) -> None:
        """Translate the precision display name back to its config code."""
        display = self._compute_display_var.get()
        for code, name in self._AUTO_CHOICE_DISPLAY.items():
            if name == display:
                self.compute_type_var.set(code)
                return
        self.compute_type_var.set(display)

    def _apply_speed_preset(self, _event=None) -> None:
        """Apply the selected speed preset to the advanced controls."""
        preset = self.speed_preset_var.get()
        vals = self.SPEED_PRESETS.get(preset)
        if vals is None:
            return  # "custom" -- leave everything alone
        self.beam_size_var.set(str(vals["beam_size"]))
        self.vad_var.set(vals["vad_filter"])
        self.condition_on_previous_text_var.set(vals["condition_on_previous_text"])
        self.batch_size_var.set(str(vals["batch_size"]))

    def _detect_preset_from_values(self) -> str:
        """Return the preset name matching current advanced values, or 'custom'."""
        try:
            current = {
                "beam_size": int(self.beam_size_var.get()),
                "vad_filter": self.vad_var.get(),
                "condition_on_previous_text": self.condition_on_previous_text_var.get(),
                "batch_size": int(self.batch_size_var.get()),
            }
        except (ValueError, TypeError):
            return "custom"
        for name, vals in self.SPEED_PRESETS.items():
            if current == vals:
                return name
        return "custom"

    def _on_language_display_changed(self) -> None:
        """Translate the human-readable language display back to ISO code."""
        display = self._lang_display_var.get()
        # Reverse lookup: find the ISO code for this display name
        for code, name in LANGUAGE_DISPLAY.items():
            if name == display:
                self.language_var.set(code)
                break
        self._on_language_changed()

    def _on_language_changed(self) -> None:
        """Auto-select the best model when the user changes the language.

        Rebuilds the model list (language-matching first), then picks the
        best model: saved preference > recommended > any matching affinity.
        """
        lang = self.language_var.get().strip()
        # Rebuild model list so language-matching models come first
        self.refresh_models()

        labels = list(self.model_map.keys())
        if not labels:
            return

        # 1. Saved per-language preference — a model spec, matched against
        # what the offered labels resolve to. Paths are compared normalised,
        # so a spec written by the dialog on one launch still matches the
        # detection on the next.
        def _norm(spec: str) -> str:
            return str(Path(spec)) if ("/" in spec or "\\" in spec) else spec

        saved = self.config_data.get(f"last_model_{lang}", "")
        if saved:
            saved_norm = _norm(saved)
            for label, spec in self.model_map.items():
                if _norm(spec) == saved_norm:
                    self.model_var.set(label)
                    return
            # A saved repository id whose model is cached is offered under
            # its local path, so no spec compares equal; the display name
            # the id resolves to identifies the same entry in the list.
            saved_name = KNOWN_MODELS.get(saved, {}).get("friendly", "")
            if saved_name:
                for label in labels:
                    friendly, _, _ = parse_model_label(label)
                    if friendly == saved_name:
                        self.model_var.set(label)
                        return

        # 2. Recommended model for this language, matched by the display
        # name its spec carries — the same name whether the model is
        # cached or still to download.
        rec_name = recommended_display_name(lang)
        if rec_name:
            for label in labels:
                if rec_name in label:
                    self.model_var.set(label)
                    return

        # 3. Any model with matching language affinity
        for label in labels:
            if self.model_langs.get(label) == lang:
                self.model_var.set(label)
                return

        # 4. For 'auto' or no match, keep current selection

    def _update_banner(self, state: str, text: str = "") -> None:
        """Put *state* on the banner, or take the banner off with no *text*.

        The strip is always packed; without a word it takes the window's own
        colour and disappears into it. Colour changes fade over four frames.
        """
        color_map = {
            "idle":     (self.CLR_IDLE_BG,    self.CLR_IDLE_FG),
            "ready":    (self.CLR_IDLE_BG,    self.CLR_IDLE_FG),
            "running":  (self.CLR_RUNNING_BG, self.CLR_RUNNING_FG),
            "paused":   (self.CLR_PAUSED_BG,  self.CLR_PAUSED_FG),
            # A run the user ended is neither a success nor a fault.
            "stopped":  (self.CLR_IDLE_BG,    self.CLR_IDLE_FG),
            "complete": (self.CLR_SUCCESS_BG,  self.CLR_SUCCESS_FG),
            "error":    (self.CLR_ERROR_BG,    self.CLR_ERROR_FG),
        }
        target_bg, fg = color_map.get(state, color_map["idle"])
        if not text:
            self._banner_last_state = "idle"
            self._banner_frame.configure(background=C.BG_PRIMARY)
            self._banner_label.configure(text="", background=C.BG_PRIMARY)
            return
        self._banner_label.configure(text=text)
        # Animate background transition
        prev_state = getattr(self, "_banner_last_state", "idle")
        self._banner_last_state = state
        if prev_state != state:
            self._animate_banner_bg(target_bg, fg, steps=4, interval=40)
        else:
            self._banner_frame.configure(background=target_bg)
            self._banner_label.configure(background=target_bg,
                                         foreground=fg)

    def _animate_banner_bg(self, target_hex: str, target_fg: str,
                           steps: int = 4, interval: int = 40) -> None:
        """Fade the banner to its new colours over `steps` frames.

        The ink fades in step with the ground: new-state text set
        instantly on the old state's background bottomed out below
        readable contrast for the length of the fade.
        """
        try:
            current_hex = self._banner_frame.cget("background")
            cr, cg, cb = self._hex_to_rgb(current_hex)
            tr, tg, tb = self._hex_to_rgb(target_hex)
            fr0, fg0, fb0 = self._hex_to_rgb(
                self._banner_label.cget("foreground"))
            fr1, fg1, fb1 = self._hex_to_rgb(target_fg)
        except (ValueError, TypeError):
            self._banner_frame.configure(background=target_hex)
            self._banner_label.configure(background=target_hex,
                                         foreground=target_fg)
            return
        for i in range(1, steps + 1):
            frac = i / steps
            bg_hex = "#%02x%02x%02x" % (int(cr + (tr - cr) * frac),
                                        int(cg + (tg - cg) * frac),
                                        int(cb + (tb - cb) * frac))
            fg_hex = "#%02x%02x%02x" % (int(fr0 + (fr1 - fr0) * frac),
                                        int(fg0 + (fg1 - fg0) * frac),
                                        int(fb0 + (fb1 - fb0) * frac))
            self.after(i * interval, self._set_banner_color, bg_hex, fg_hex)

    def _set_banner_color(self, color: str, fg: str = "") -> None:
        """Apply one frame's colours to the banner frame and label."""
        try:
            self._banner_frame.configure(background=color)
            self._banner_label.configure(background=color)
            if fg:
                self._banner_label.configure(foreground=fg)
        except Exception:
            pass

    @staticmethod
    def _hex_to_rgb(hex_color: str) -> tuple:
        """Convert a hex color string to (r, g, b) tuple."""
        h = hex_color.lstrip("#")
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))

    def _count_by_status(self) -> dict:
        """How many queued files sit at each status.

        Read from the queue, which is where a status lives — the rows render
        it. A path the queue holds no status for counts as Queued, the same
        answer the queue itself gives when it looks for the next file.
        """
        counts = {QUEUED: 0, RUNNING: 0, DONE: 0, FAILED: 0, CANCELLED: 0}
        statuses = self.file_status
        for path_str in self.file_paths:
            status = statuses.get(path_str, QUEUED)
            if status in counts:
                counts[status] += 1
        return counts

    def _update_contextual_banner(self, worker_finished: bool = False) -> None:
        """Update banner and start button to reflect the queue's current state.

        Called after any mutation that changes file statuses outside of a running
        job: _append_files, remove_selected_files, clear_files, _retry_failed,
        and the 'done' event handler.

        worker_finished=True bypasses the is_alive() guard: during the 'done'
        event drain the worker thread may still be tearing down (model unload
        can outlast the 120 ms poll), yet the run is logically over and the
        Continue button text must be set now, not never.
        """
        if not worker_finished and self.worker_thread and self.worker_thread.is_alive():
            return  # running state is managed by _apply_app_state("running")

        counts = self._count_by_status()
        # Start requeues Cancelled rows (see _requeue_cancelled), so they count
        # toward what a Start/Continue press would actually run.
        queued = counts[QUEUED] + counts[CANCELLED]
        done = counts[DONE]
        failed = counts[FAILED]
        has_history = done > 0 or failed > 0

        # A queue waiting to be started is not a run state, so it carries no
        # banner. What it holds is said by the plan card and by the button
        # below, which is what this method still owns.
        if queued > 0 and has_history:
            self._update_banner("idle")
            self.title(APP_TITLE)
            self._taskbar.clear()
            self.start_button.config(text=f"  Continue ({plural(queued, 'file')})  ")
        elif queued > 0:
            self._update_banner("idle")
            self.title(APP_TITLE)
            self._taskbar.clear()
            self.start_button.config(text="  Start transcription  ")
        elif done > 0 and failed == 0:
            # All done, nothing pending — keep completion banner. The
            # button names what a press would do, and with nothing left to
            # run that is a fresh start, not a continuation.
            self.start_button.config(text="  Start transcription  ")
        elif failed > 0:
            # Has failures, nothing queued — keep error banner
            self.start_button.config(text="  Start transcription  ")
        else:
            # Empty queue
            self._apply_app_state("idle")
            self.start_button.config(text="  Start transcription  ")

    def _apply_app_state(self, state: str, **kwargs) -> None:
        """Transform the UI based on application state: 'idle', 'running', or 'complete'.

        kwargs for 'running': idx (int), total (int), filename (str), file_pct (float)
        kwargs for 'complete': message (str), done (int), failed (int), wall_seconds (float),
                               cancelled (bool), stopped (bool)
        """
        if state == "running":
            idx = kwargs.get("idx", 0)
            total = kwargs.get("total", 0)
            filename = kwargs.get("filename", "")
            file_pct = kwargs.get("file_pct", -1)
            if idx == 0 and file_pct < 0:
                # Pre-file phase (model load/download; file_started always has
                # idx >= 1) \u2014 "Transcribing 0/N: loading model…" reads like a
                # stall, so name the phase instead.
                # A steady state carries no ellipsis; the banner beside
                # it never did.
                self.title(f"Loading model \u2014 {APP_TITLE}")
                self._taskbar.set_state(TaskbarProgress.TBPF_NORMAL)
                # The run has begun as far as the window is concerned.
                self._update_banner(
                    "running",
                    presenter.running_banner_word(self._surface_phase()))
                self._hide_plan_card()
                return
            pct_str = f" \u00b7 {file_pct:.0f}%" if file_pct >= 0 else ""
            filename = bidi_name(filename)  # Hebrew names + digits scramble without an RTL base
            # The queue can shrink while a run is going, so the file being
            # worked on can outnumber the files left to do. Counting past the
            # total reads as an error in the app rather than as what it is,
            # which is a queue the user edited.
            shown_total = max(idx, total)
            self.title(
                f"[{idx}/{shown_total}{pct_str}] {filename} \u2014 {APP_TITLE}")
            self._taskbar.set_state(TaskbarProgress.TBPF_NORMAL)
            if shown_total > 0:
                done_frac = max(0, idx - 1) + (file_pct / 100.0 if file_pct >= 0 else 0)
                self._taskbar.set_progress(
                    int(min(done_frac, float(shown_total)) * 1000),
                    shown_total * 1000)
            # The banner names the state — following the phase, so a
            # six-minute speaker pass is not announced as transcription.
            # The file and its percentage are the run card's, and the
            # title carries them for a minimised window.
            self._update_banner(
                "running",
                presenter.running_banner_word(self._surface_phase()))
            self._hide_plan_card()
        elif state == "complete":
            done = kwargs.get("done", 0)
            failed = kwargs.get("failed", 0)
            wall = kwargs.get("wall_seconds", 0.0)
            wall_str = format_hms(wall) if wall > 0 else ""
            if kwargs.get("cancelled") or kwargs.get("stopped"):
                # Interrupted by the user — neutral render, never the green
                # success banner (and not the error one: nothing went wrong).
                word = "Cancelled" if kwargs.get("cancelled") else "Stopped"
                title_tag = f"[{word}: {done} done]"
                if wall_str:
                    title_tag += f" ({wall_str})"
                self.title(f"{title_tag} — {APP_TITLE}")
                self._taskbar.clear()
                # Each route out keeps its own word, the same pair the
                # result card uses. What was produced and what is left are
                # that card's, which is on screen beneath it.
                self._update_banner("stopped", presenter.banner_word(
                    "cancelled" if kwargs.get("cancelled") else "stopped"))
                self._notify_completion(kwargs.get("message", "Transcription complete."))
                return
            if failed > 0:
                title_tag = f"[Done: {done}, {failed} failed]"
            else:
                title_tag = f"[Done: {done}]"
            if wall_str:
                title_tag += f" ({wall_str})"
            self.title(f"{title_tag} \u2014 {APP_TITLE}")
            # The run finished either way. A file that did not work is named
            # on the amber strip in the pane, with the way to try it again
            # beside it; painting the top of the window red as well would
            # call a run that produced most of its transcripts a failure.
            if failed > 0:
                self._taskbar.set_state(TaskbarProgress.TBPF_ERROR)
                self._taskbar.set_progress(done * 1000, (done + failed) * 1000)
            else:
                self._taskbar.set_progress(1000, 1000)
                self._taskbar.clear()
            self._update_banner("complete", presenter.banner_word("complete"))
            self._notify_completion(kwargs.get("message", "Transcription complete."))
        elif state == "failed":
            # Fatal run failure (setup/model error or an unexpected worker crash).
            # Render an explicit error state — never the green success banner that
            # the 'complete' path shows when failed == 0.
            message = kwargs.get("message", "Run failed.")
            wall = kwargs.get("wall_seconds", 0.0)
            wall_str = format_hms(wall) if wall > 0 else ""
            title_tag = "[Failed]" + (f" ({wall_str})" if wall_str else "")
            self.title(f"{title_tag} — {APP_TITLE}")
            self._taskbar.set_state(TaskbarProgress.TBPF_ERROR)
            # The one state that keeps the red: the run itself died, and
            # there is no result card under it to explain what happened.
            self._update_banner("error", presenter.banner_word("failed"))
            # First line only: the message may carry a full traceback (already
            # in the log file), which must not be pushed into an OS notification.
            self._notify_completion(message.split("\n", 1)[0].strip() or "Run failed.")
        else:  # idle
            self.title(APP_TITLE)
            self._taskbar.clear()
            self._update_banner("idle")

    def _notify_completion(self, message: str) -> None:
        """Announce the end of a run: a bell when focused, a toast when not.

        The *message* typically includes completion stats
        (e.g. "Done. 3 files\\nAudio: 01:23 | Real time: 00:15 | Speed: 5.5x").

        The banner and title already carry the result on a focused window, so
        that case rings instead of raising a desktop notification.
        """
        import sys as _sys
        try:
            if self.focus_displayof() is not None:
                try:
                    self.bell()
                except Exception:
                    logger.debug("Bell on completion failed", exc_info=True)
                return
        except Exception:
            logger.debug("Could not check window focus", exc_info=True)

        # Flatten to a single line for notification systems that
        # don't handle newlines well.
        flat = message.replace("\n", "  —  ").strip()

        # Windows: flash taskbar + sound + balloon tip
        if _sys.platform == "win32":
            try:
                import ctypes
                # Flash the app's taskbar button. GetConsoleWindow() is NULL in
                # the windowed build (pythonw / PyInstaller windowed exe); the
                # app HWND comes from GetParent(winfo_id()), same as
                # TaskbarProgress in widgets.py.
                hwnd = ctypes.windll.user32.GetParent(self.winfo_id())
                if hwnd:
                    ctypes.windll.user32.FlashWindow(hwnd, True)
                import winsound
                winsound.MessageBeep(winsound.MB_ICONASTERISK)
            except Exception:
                logger.debug("Windows flash/sound failed", exc_info=True)
            # Best-effort toast via PowerShell (.NET BalloonTip)
            try:
                ps_title = APP_TITLE.replace("'", "''")
                ps_msg = flat.replace("'", "''")
                ps_script = (
                    "[void][System.Reflection.Assembly]"
                    "::LoadWithPartialName('System.Windows.Forms');"
                    "$n = New-Object System.Windows.Forms.NotifyIcon;"
                    "$n.Icon = [System.Drawing.SystemIcons]::Information;"
                    "$n.Visible = $true;"
                    f"$n.ShowBalloonTip(5000, '{ps_title}', '{ps_msg}', "
                    "[System.Windows.Forms.ToolTipIcon]::Info);"
                    "Start-Sleep -Seconds 6; $n.Dispose()"
                )
                subprocess.Popen(
                    ["powershell", "-WindowStyle", "Hidden", "-Command", ps_script],
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except Exception:
                logger.debug("Windows balloon tip failed", exc_info=True)
            return
        # macOS: osascript notification
        elif _sys.platform == "darwin":
            try:
                safe = flat.replace("\\", "\\\\").replace('"', '\\"')
                subprocess.Popen([
                    "osascript", "-e",
                    f'display notification "{safe}" with title "{APP_TITLE}"',
                ])
                return
            except Exception:
                logger.debug("macOS notification failed", exc_info=True)
        # Linux: notify-send
        else:
            try:
                subprocess.Popen(["notify-send", APP_TITLE, flat])
                return
            except Exception:
                logger.debug("Linux notification failed", exc_info=True)
        # Universal fallback: bell
        try:
            self.bell()
        except Exception:
            logger.debug("Bell fallback failed", exc_info=True)

    def _setup_dnd(self, target: tk.Widget) -> None:
        """Try to enable native drag-and-drop. Logs install hint if tkinterdnd2 is absent."""
        try:
            import tkinterdnd2
            # TranscriberApp subclasses tk.Tk, so the tkdnd Tcl package is never
            # auto-loaded (that only happens for a TkinterDnD.Tk root). Load it
            # explicitly once — otherwise drop_target_register raises TclError on
            # every platform and drag-and-drop silently does nothing.
            if not getattr(self, "_tkdnd_loaded", False):
                tkinterdnd2.TkinterDnD._require(self)
                self._tkdnd_loaded = True
            target.drop_target_register("DND_Files")  # type: ignore[attr-defined]
            target.dnd_bind("<<Drop>>", self._on_dnd_drop)  # type: ignore[attr-defined]
            # Only now is dropping actually wired up. _tkdnd_loaded means the
            # Tcl package loaded, which is true even when the two calls above
            # raise; anything that promises the gesture to the user must key
            # off this flag instead.
            self._dnd_enabled = True
            logger.debug("Drag-and-drop enabled via tkinterdnd2")
        except ImportError:
            logger.info("Drag-and-drop disabled: install tkinterdnd2 to enable "
                        "(pip install tkinterdnd2)")
        except Exception:
            logger.debug("Drag-and-drop setup failed (tkinterdnd2 present but unsupported)",
                         exc_info=True)

    def _on_dnd_drop(self, event) -> None:
        """Handle files dropped via native drag-and-drop."""
        # Files arriving from outside are not a row being moved inside: put
        # down anything a drag was holding before the queue changes under it.
        self._end_drag()
        raw = event.data if hasattr(event, "data") else ""
        # tkinterdnd2 returns space-separated paths; paths with spaces are wrapped in {}
        files = []
        if "{" in raw:
            files = re.findall(r"\{([^}]+)\}", raw)
            remaining = re.sub(r"\{[^}]+\}", "", raw).strip()
            if remaining:
                files.extend(remaining.split())
        else:
            files = raw.split()
        # One pass, one Path per item: this runs on the Tk main thread inside
        # the <<Drop>> handler, and is_file()/is_dir() each cost a stat — which
        # on a synced or networked folder can mean fetching a placeholder.
        # Folders are counted apart from unsupported files: their contents may
        # be perfectly supported, so calling them "unsupported" would be wrong.
        audio_files: List[str] = []
        folders = 0
        rejected = 0
        for f in files:
            p = Path(f)
            if p.suffix.lower() in AUDIO_EXTENSIONS and p.is_file():
                audio_files.append(f)
            elif p.is_dir():
                folders += 1
            else:
                rejected += 1
        if audio_files:
            if self._append_files(audio_files) is None:
                return  # a run is active; _append_files already explained
            if folders:
                self.log(f"Ignored {plural(folders, 'dropped folder')} — "
                         f"use \"Add folder\" to include their contents.")
            if rejected:
                self.log(f"Skipped {plural(rejected, 'unsupported dropped item')}.")
        elif folders:
            self._notify_no_files(
                "Dropping a folder doesn't add what's inside it.\n"
                "Use \"Add folder\" to add a folder and its sub-folders.")
        elif files:
            self._notify_no_files(
                "None of the dropped items are supported audio/video files.")

    def _notify_no_files(self, message: str,
                         title: str = "No files added") -> None:
        """Show a "nothing was added" notice without blocking the caller.

        Deferred because drag-and-drop reaches this from inside the <<Drop>>
        handler: the DND protocol completes only once that handler returns, so
        a modal opened synchronously holds the drag source (Explorer, Finder)
        until the user dismisses it. The pending flag keeps a burst of bad
        drops from stacking identical dialogs.
        """
        if self._no_files_notice_pending:
            return
        self._no_files_notice_pending = True

        def _show() -> None:
            self._no_files_notice_pending = False
            messagebox.showinfo(title, message, parent=self)

        self.after(1, _show)

    def _update_empty_state(self) -> None:
        """Show the message inside the list while the list is empty.

        Placed over the tree's body rather than gridded over its container,
        so the four headings and the list's own border stay on screen: they
        name what the app is about to show, and they teach most at the
        moment there is nothing under them.

        The toolbar's Add files carries the accent while there is nothing to
        do but add — emphasis goes to the control that already exists,
        rather than to a second copy of it inside the list.
        """
        empty = not self.file_paths
        if empty:
            self._empty_frame.place(in_=self.file_tree, relx=0.5, rely=0.5,
                                    anchor="center")
            self._empty_frame.lift()
        elif self._empty_frame.winfo_manager():
            self._empty_frame.place_forget()
        self._set_button_variant(self._btn_add_files,
                                 "primary" if empty else "secondary")

    # --- Right-click context menu for file tree ---

    def _on_tree_right_click(self, event) -> None:
        """Show context menu on right-click and select the row under cursor."""
        row_id = self.file_tree.identify_row(event.y)
        if row_id:
            # Select the right-clicked row if not already selected
            if row_id not in self.file_tree.selection():
                self.file_tree.selection_set(row_id)
            # Enable/disable "Show error" based on whether selection has errors
            selected = self.file_tree.selection()
            item_to_path = {v: k for k, v in self.file_items.items()}
            has_error = any(
                item_to_path.get(item, "") in self.file_errors
                for item in selected
            )
            self._tree_menu.entryconfig("Show error", state="normal" if has_error else "disabled")
            is_running = self._run_active()
            self._tree_menu.entryconfig(
                "Remove selected",
                state="normal" if (not is_running or self._removable_selection())
                else "disabled")
            # Reuse the state the toolbar already computed so the menu offers
            # exactly the same actions, including at the list boundaries.
            self._update_move_button_state()
            for label, key in (("Move to top", "top"), ("Move up", "up"),
                               ("Move down", "down"), ("Move to bottom", "bottom")):
                self._tree_menu.entryconfig(
                    label,
                    state="normal" if self._move_capability[key] else "disabled")
            # Enable "Retry failed" only when failed/cancelled rows exist anywhere
            retryable = bool(self._retryable_paths())
            self._tree_menu.entryconfig(
                "Retry failed",
                state="normal" if (retryable and not is_running) else "disabled")
            self._tree_menu.tk_popup(event.x_root, event.y_root)

    def _path_for_item(self, item_id: str) -> str:
        """The queue path a tree row stands for, or "" if it stands for none.

        `file_items` maps path to row, and every caller here has the row and
        wants the path — so the one reverse lookup lives in one place.
        """
        for path_str, known_id in self.file_items.items():
            if known_id == item_id:
                return path_str
        return ""

    def _show_file_error(self, path_str: Optional[str] = None) -> None:
        """Display the stored error message for a file.

        Named or not: the context menu acts on the selection, a click in the
        Transcript column names the row it landed on.
        """
        if path_str is None:
            selected = self.file_tree.selection()
            if not selected:
                return
            path_str = self._path_for_item(selected[0])
        error = self.file_errors.get(path_str)
        if not error:
            messagebox.showinfo("No error", "No error recorded for this file.", parent=self)
            return
        # A dialog of its own rather than a messagebox: the row carries one
        # sentence, and the log file holds the full record of the failure —
        # this is the one surface a failed file offers, so it is where the
        # way to that record belongs.
        _s = self._s
        dlg = tk.Toplevel(self)
        dlg.withdraw()
        dlg.title(f"Error: {bidi_name(Path(path_str).name)}")
        dlg.resizable(False, False)
        dlg.transient(self)
        if self._icon_path:
            dlg.iconbitmap(self._icon_path)
        frame = ttk.Frame(dlg, padding=_s(16))
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text=error, wraplength=_s(420),
                  justify="left").pack(anchor="w")
        ttk.Label(frame, text="The log folder holds the technical details.",
                  font=self.FONT_SMALL,
                  foreground=C.TEXT_MUTED).pack(anchor="w", pady=(_s(8), 0))
        btns = ttk.Frame(frame)
        btns.pack(fill="x", pady=(_s(14), 0))

        def _open_logs():
            try:
                _open_path(get_log_dir())
            except Exception:
                logger.debug("Could not open the log folder", exc_info=True)

        self._make_button(btns, text="Open log folder",
                          command=_open_logs).pack(side="left")
        self._make_button(btns, text="Close",
                          command=dlg.destroy).pack(side="right")
        self._bind_dialog_dismiss(dlg, dlg.destroy)
        self._center_dialog(dlg)
        dlg.grab_set()

    def _on_tree_double_click(self, event) -> None:
        """Double-click on a failed row shows its full error."""
        row_id = self.file_tree.identify_row(event.y)
        if not row_id:
            return
        path_str = self._path_for_item(row_id)
        if path_str in self.file_errors:
            self._show_file_error(path_str)

    def _hovered_row_path(self) -> str:
        """The full path of the row under the pointer, for its tooltip."""
        return (self._path_for_item(self._hover_row_id)
                if self._hover_row_id else "")

    def _transcript_cell_offer(self, event) -> str:
        """What the Transcript cell under the pointer offers, if anything.

        A Treeview cannot colour one cell, so the only way to show that this
        cell is a control and the rest of the row is another is the cursor.
        """
        if self.file_tree.identify_region(event.x, event.y) != "cell":
            return ""
        if self.file_tree.identify_column(event.x) != TRANSCRIPT_COLUMN:
            return ""
        row_id = self.file_tree.identify_row(event.y)
        path_str = self._path_for_item(row_id) if row_id else ""
        if not path_str:
            return ""
        return self._transcript_cell(
            path_str, self.file_status.get(path_str, QUEUED))

    def _on_tree_hover(self, event) -> None:
        """Highlight the row under cursor with a subtle tint."""
        # A drag owns the pointer; leave the cursor to it.
        if self._drag_path is None:
            offered = self._transcript_cell_offer(event)
            wanted = "hand2" if offered else ""
            if wanted != getattr(self, "_tree_cursor", ""):
                self._tree_cursor = wanted
                self.file_tree.configure(cursor=wanted)
        row_id = self.file_tree.identify_row(event.y)
        if row_id == self._hover_row_id:
            return
        # Remove hover from previous row
        if self._hover_row_id and self.file_tree.exists(self._hover_row_id):
            tags = self.file_tree.item(self._hover_row_id, "tags")
            new_tags = tuple(t for t in tags if t != "hover")
            self.file_tree.item(self._hover_row_id, tags=new_tags)
        # Apply hover to new row
        self._hover_row_id = row_id
        if row_id:
            tags = self.file_tree.item(row_id, "tags")
            if "hover" not in tags:
                self.file_tree.item(row_id, tags=tags + ("hover",))
        # The row changed, so the tip's text has: start its delay again.
        self._row_tip.retarget()

    def _on_tree_leave(self, event) -> None:
        """Remove hover highlight when cursor leaves the tree."""
        if getattr(self, "_tree_cursor", ""):
            self._tree_cursor = ""
            self.file_tree.configure(cursor="")
        if self._hover_row_id and self.file_tree.exists(self._hover_row_id):
            tags = self.file_tree.item(self._hover_row_id, "tags")
            new_tags = tuple(t for t in tags if t != "hover")
            self.file_tree.item(self._hover_row_id, tags=new_tags)
        self._hover_row_id = None
        self._row_tip.cancel()

    def _failed_paths(self) -> List[str]:
        """The queued files this run could not transcribe."""
        statuses = self.file_status
        return [p for p in self.file_paths
                if statuses.get(p, QUEUED) == FAILED]

    def _retryable_paths(self) -> List[str]:
        """The queued files a retry would run again — failed and cancelled."""
        statuses = self.file_status
        return [p for p in self.file_paths
                if statuses.get(p, QUEUED) in (FAILED, CANCELLED)]

    def _retry_failed(self) -> None:
        """Re-queue all 'Failed' or 'Cancelled' files and re-run transcription."""
        failed_paths = self._retryable_paths()
        if not failed_paths:
            messagebox.showinfo("Nothing to retry", "No failed or cancelled files in the queue.", parent=self)
            return
        # Check before touching any row: set_tree_row writes the status map the
        # running worker reads, and clearing file_errors is not reversible.
        if self._run_active():
            self._notify_run_busy("failed files can't be retried.")
            return
        # The reset happens inside the run, once it is certain to start. A
        # Start that stops at the settings — no output folder, a declined
        # download — would otherwise have already thrown away the statuses
        # and the messages saying what went wrong.
        self.log(f"Retrying {plural(len(failed_paths), 'failed file')}.")
        self.start_transcription(retry_failed=True)

    def _copy_file_path(self) -> None:
        """Copy the path(s) of all selected files to the clipboard, one per line."""
        selected = self.file_tree.selection()
        if not selected:
            return
        item_to_path = {v: k for k, v in self.file_items.items()}
        paths = [item_to_path.get(item, "") for item in selected]
        paths = [p for p in paths if p]
        if paths:
            self.clipboard_clear()
            self.clipboard_append("\n".join(paths))
            n = len(paths)
            self.log(f"Copied {plural(n, 'file path')} to clipboard.")

    # --- Queue reorder ---

    def _move_selection_top(self) -> None:
        self._move_selected("top")

    def _move_selection_up(self) -> None:
        self._move_selected("up")

    def _move_selection_down(self) -> None:
        self._move_selected("down")

    def _move_selection_bottom(self) -> None:
        self._move_selected("bottom")

    # Every route into a move — the context menu, the keyboard shortcuts and
    # the drag — goes through _move_selected, which asks _reordered whether
    # the direction is open. Nothing needs to re-decide that for itself.

    def _is_queued(self, path_str: str) -> bool:
        """Whether *path_str* may still change places in the queue.

        A file is movable while it is queued; once the run has taken it, its
        place is settled. The queue answers, not the row that shows it.
        """
        return self.file_status.get(path_str, QUEUED) == QUEUED

    def _is_movable_index(self, idx: int) -> bool:
        """Whether the file at index *idx* may still change places."""
        return self._is_queued(self.file_paths[idx])

    def _movable_flags(self) -> List[bool]:
        """Which rows may still change places, in queue order."""
        return [self._is_queued(p) for p in self.file_paths]

    def _build_row_images(self) -> None:
        """The picture every queue row carries: a drag grip, then the mark for
        the file's kind, then the gap the name begins after.

        A Treeview cell has one image slot and Tk sets the name flush against
        whatever is in it, so the grip, the mark and the spacing between them
        are composed into a single picture — one per kind, and one per
        movability, since a row that cannot move keeps the grip's width as
        blank space and no file name shifts as the run advances.
        """
        gap = self._s(QUEUE_ICON_GAP_PX)
        grip = load_icon("grip", self._dpi_scale)
        grip_w = grip.width() if grip else self._s(10)
        marks = {kind: load_icon(kind, self._dpi_scale)
                 for kind in ("audio", "video")}
        mark_w = max((m.width() for m in marks.values() if m),
                     default=self._s(15))
        height = max([grip.height() if grip else 0]
                     + [m.height() for m in marks.values() if m]
                     + [self._s(15)])
        self._row_image_width = grip_w + gap + mark_w + gap

        self._row_images = {}
        for kind, mark in marks.items():
            for movable in (False, True):
                image = tk.PhotoImage(width=self._row_image_width,
                                      height=height)
                if movable and grip:
                    self._paste_icon(image, grip, 0,
                                     (height - grip.height()) // 2)
                if mark:
                    self._paste_icon(image, mark, grip_w + gap,
                                     (height - mark.height()) // 2)
                self._row_images[(kind, movable)] = image

    def _paste_icon(self, target, source, x: int, y: int) -> None:
        """Draw *source* onto *target* at (x, y), keeping its soft edges.

        Tkinter's own copy() has no compositing rule, and the default one
        replaces the destination outright — which would square off every
        anti-aliased pixel against a transparent ground.
        """
        self.tk.call(str(target), "copy", str(source), "-to", x, y,
                     "-compositingrule", "overlay")

    def _row_image(self, path_str: str):
        """The picture for one row: its file kind, and whether it can move."""
        return self._row_images[(file_kind(path_str),
                                 self._is_queued(path_str))]

    # --- Dragging a row to reorder it -------------------------------------

    def _drag_press(self, event) -> None:
        """Remember where a press landed. A drag begins only if it moves."""
        self._end_drag()
        item_id = self.file_tree.identify_row(event.y)
        if not item_id:
            return
        path = self._path_for_item(item_id)
        try:
            index = self.file_paths.index(path)
        except ValueError:
            return
        if self._is_movable_index(index):
            self._drag_path = path
            self._drag_from = index
            self._drag_start_y = event.y
            # Elide the name once, here: the File column cannot change width
            # while a row is being dragged over it, and the measurement is
            # per-character.
            self._drag_label = self._tree_file_display(Path(path).name)

    def _drag_motion(self, event) -> None:
        """Lift the row once the press has travelled, then aim the line."""
        if self._drag_path is None:
            return
        if (self._drag_row.winfo_manager() == ""
                and abs(event.y - self._drag_start_y) < DRAG_THRESHOLD_PX):
            return
        span = movable_span(self._movable_flags(), self._drag_from)
        item_id = self.file_tree.identify_row(event.y)
        row = next((i for i, p in enumerate(self.file_paths)
                    if self.file_items.get(p) == item_id), None) \
            if item_id else None
        if row is None:
            # Off the ends of the list: the far end of what the drag reaches.
            target = span[1] + 1 if event.y > self._drag_start_y else span[0]
        else:
            box = self.file_tree.bbox(item_id)
            past = bool(box) and event.y - box[1] > box[3] // 2
            target = drop_index(row, past, span)
        self._drag_target = target
        self._place_drag_row(event.y)
        self._place_drag_line(target, span)

    def _drag_release(self, event=None) -> None:
        """Put the row down where the line stood."""
        path, source, target = (self._drag_path, self._drag_from,
                                self._drag_target)
        lifted = self._drag_row.winfo_manager() != ""
        self._end_drag()
        if not lifted or path is None or target is None:
            return
        if target in (source, source + 1):
            return                     # put down where it already was
        order = order_after_drop(self.file_paths, source, target)
        self._queue.reorder_queued(order)
        self.refresh_file_tree()
        self.update_overall_summary()
        item_id = self.file_items.get(path)
        if item_id:
            self.file_tree.selection_set(item_id)
        self._flash_rows([path])

    def _end_drag(self) -> None:
        """Take the lifted row and the line off the list."""
        for widget in (self._drag_row, self._drag_line):
            if widget.winfo_manager():
                widget.place_forget()
        self._drag_path = None
        self._drag_from = None
        self._drag_target = None

    def _place_drag_row(self, pointer_y: int) -> None:
        """The lifted row, following the pointer over the list."""
        self._drag_row.configure(text=self._drag_label)
        self._drag_row.place(x=0, y=max(0, pointer_y - self._s(11)),
                             width=self.file_tree.winfo_width())
        self._drag_row.lift()

    def _place_drag_line(self, target: int, span) -> None:
        """The line showing where the row would land."""
        rows = [self.file_items.get(p) for p in self.file_paths]
        if target < len(rows) and rows[target]:
            box = self.file_tree.bbox(rows[target])
            y = box[1] if box else None
        else:
            box = self.file_tree.bbox(rows[-1]) if rows and rows[-1] else None
            y = box[1] + box[3] if box else None
        if y is None:
            if self._drag_line.winfo_manager():
                self._drag_line.place_forget()
            return
        self._drag_line.place(x=0, y=max(0, y - 1),
                              width=self.file_tree.winfo_width(),
                              height=self._s(2))
        self._drag_line.lift()

    def _reordered(self, direction: str):
        """The order the queue would take, and the rows that would move.

        Pure: it works on a copy and applies nothing. One owner for the
        question "can the selection move this way?" — the menu greys itself
        by asking, the keys refuse by asking, and the move itself is this
        answer applied, so the three cannot disagree.

        Returns ``(order, moving_paths)``, or ``None`` when nothing moves.
        """
        selected = self.file_tree.selection()
        if not selected:
            return None

        # Map selected item_ids to their indices in file_paths
        item_to_path = {v: k for k, v in self.file_items.items()}
        path_to_idx = {p: i for i, p in enumerate(self.file_paths)}

        # Collect indices of selected Queued rows only
        movable_indices = []
        for item_id in selected:
            path = item_to_path.get(item_id)
            if path is None:
                continue
            idx = path_to_idx.get(path)
            if idx is None:
                continue
            if self._is_movable_index(idx):
                movable_indices.append(idx)

        if not movable_indices:
            return None

        movable_indices.sort()
        movable_set = set(movable_indices)
        moving_paths = [self.file_paths[i] for i in movable_indices]

        # Compute the new order on a copy; the queue adopts it in one
        # atomic step, and checks it there against what the run holds at
        # that moment — this snapshot may already have gone stale.
        order = list(self.file_paths)
        if direction == "up":
            # Process ascending: each row swaps with the row above if it's
            # not immovable; positions are tracked as the order mutates.
            positions = list(movable_indices)  # current positions, updated after each swap
            for pi, pos in enumerate(positions):
                target = pos - 1
                if target < 0:
                    continue
                if target in set(positions[:pi]):
                    continue  # blocked by sibling that couldn't move
                if not self._is_queued(order[target]):
                    continue  # immovable wall
                order[pos], order[target] = order[target], order[pos]
                positions[pi] = target

        elif direction == "down":
            # Process descending: each row swaps with the row below
            positions = list(movable_indices)
            for pi in range(len(positions) - 1, -1, -1):
                pos = positions[pi]
                target = pos + 1
                if target >= len(order):
                    continue
                if target in set(positions[pi + 1:]):
                    continue  # blocked by sibling that couldn't move
                if not self._is_queued(order[target]):
                    continue  # immovable wall
                order[pos], order[target] = order[target], order[pos]
                positions[pi] = target

        elif direction == "top":
            remaining = [p for i, p in enumerate(order) if i not in movable_set]
            # Insert after any leading immovable rows
            insert_at = 0
            for i, p in enumerate(remaining):
                if self._is_queued(p):
                    insert_at = i
                    break
                insert_at = i + 1
            order[:] = remaining[:insert_at] + moving_paths + remaining[insert_at:]

        elif direction == "bottom":
            remaining = [p for i, p in enumerate(order) if i not in movable_set]
            # Insert before any trailing immovable rows
            insert_at = len(remaining)
            for i in range(len(remaining) - 1, -1, -1):
                if self._is_queued(remaining[i]):
                    insert_at = i + 1
                    break
                insert_at = i
            order[:] = remaining[:insert_at] + moving_paths + remaining[insert_at:]
        else:
            return None
        if order == list(self.file_paths):
            return None
        return order, moving_paths

    def _move_selected(self, direction: str) -> None:
        """Move the selected rows, if that direction is open to them.

        Non-Queued rows are ignored and immovable rows block movement; the
        rule for both lives in _reordered. Works while a run is going, for
        the files it has not reached — the queue has the final say on which
        those are.
        """
        computed = self._reordered(direction)
        if computed is None:
            return
        order, moving_paths = computed
        # The queue has the last word: it checks the order against what the
        # run holds at this moment, which may have moved on since the list
        # above was composed. A refusal still redraws, so what is on screen
        # is what actually holds.
        self._queue.reorder_queued(order)

        # Refresh and re-select
        moved_paths = moving_paths
        self.refresh_file_tree()
        self.update_overall_summary()
        # Re-select the moved rows
        new_selection = []
        for mp in moved_paths:
            item_id = self.file_items.get(mp)
            if item_id:
                new_selection.append(item_id)
        if new_selection:
            self.file_tree.selection_set(*new_selection)
            self.file_tree.see(new_selection[0])
        self._flash_rows(moved_paths)
        self._update_move_button_state()

    def _clear_move_capability(self) -> None:
        """Nothing in the selection can move."""
        self._move_capability = {"top": False, "up": False,
                                 "down": False, "bottom": False}

    def _update_move_button_state(self) -> None:
        """Work out which way the selection can move, if any.

        Each direction is asked of the move itself: a direction is open
        exactly when performing it would change the order. The menu and the
        keyboard shortcuts read this same answer, so a direction the menu
        greys out is one the keys refuse.
        """
        self._move_capability = {
            direction: self._reordered(direction) is not None
            for direction in ("top", "up", "down", "bottom")
        }

    # -- queue facade: the FileQueue's pieces under the app's names ---------

    @property
    def file_paths(self) -> List[str]:
        return self._queue.paths

    @property
    def file_status(self) -> Dict[str, str]:
        return self._queue.status

    # -- session facade: the run's flags under the app's names --------------

    @property
    def worker_thread(self) -> Optional[threading.Thread]:
        return self._session.thread

    @property
    def pause_event(self) -> threading.Event:
        return self._session.pause_event

    def _active_file_paths(self) -> set:
        """The rows the run already has in hand, which Remove must leave alone.

        Removing a queued row mid-run is deliberately allowed (the mutation
        is guarded by the queue's lock and the worker pulls per file).
        Removing a row
        the run has already picked up is the one case that misleads: the
        transcription carries on invisibly and still writes its output, with
        no row left to show it.

        A file is in hand from the moment next_file() claims it, which is
        before its row can say so: the worker reads the file's length in
        between, and that is not instant on a long recording or a network
        share. So the claims are the answer, plus the row being transcribed,
        which covers the rest of the file's life once its claim is dropped.
        """
        if not self._run_active():
            return set()
        in_hand = self._queue.claimed_snapshot()
        if self._current_file_path:
            in_hand.add(self._current_file_path)
        return in_hand

    def _removable_selection(self) -> set:
        """Selected queue paths minus the ones the run already has in hand."""
        item_to_path = {v: k for k, v in self.file_items.items()}
        paths = {item_to_path[i] for i in self.file_tree.selection()
                 if i in item_to_path}
        return paths - self._active_file_paths()

    def _run_active(self) -> bool:
        """Single source of truth for "a transcription run is in progress".

        Not derived from the worker thread alone: the thread has not been
        started yet when the controls are locked, and is still tearing down
        when they are released. Every control that must freeze during a run
        asks this, so all of them answer the same way.
        """
        return bool(self._run_locked
                    or (self.worker_thread and self.worker_thread.is_alive()))

    def _recording_active(self) -> bool:
        """Single source of truth for "live dictation is in progress".

        Not derived from the recorder alone: it has not been constructed yet
        when the controls are frozen, and is already cleared when they are
        released. Mirrors _run_active() for the same reason.
        """
        return bool(self._recording_locked
                    or (self._recorder is not None
                        and self._recorder.is_recording()))

    def _selftest_active(self) -> bool:
        """Single source of truth for "the computer check is in progress".

        The check loads an engine of its own on the selected device and
        precision, so everything that would load a second one asks here
        first. The thread alone answers it — unlike a run, the check builds
        and starts its thread in one call from the main thread, so there is
        no window in which it is under way but the thread does not exist.
        """
        thread = getattr(self, "_selftest_thread", None)
        return bool(thread and thread.is_alive())

    def run_total(self) -> int:
        """How many files this run will process, as things stand.

        Part of the QueueHost surface, and read on the worker thread. Files
        can be removed from the queue while a run is going, so the figure is
        read here rather than held from the moment Start was pressed. Counted
        per run rather than from the whole queue: Done and Failed rows from
        earlier runs stay in the tree and are not part of this one.
        """
        return self._queue.run_total()

    # --- The run card: one file's progress, stated once -------------------

    def _toggle_run_details(self) -> None:
        """Open or close the run's own totals under the file's progress."""
        self._run_details_open = not self._run_details_open
        if self._run_details_open:
            # Packed before the first refresh: the height correction
            # below measures wrapped lines, and an unmapped Text wraps
            # at no width at all. The caches reset so the first render
            # is never skipped as already shown.
            self._details_rendered = None
            self._details_measured_width = None
            self._run_details_panel.pack(fill="x", pady=(self._s(12), 0),
                                         before=self._run_footer_rule)
            self._refresh_run_details()
            self._run_details_link.configure(text="Details ▴")
        else:
            self._run_details_panel.pack_forget()
            self._run_details_link.configure(text="Details ▾")

    def _refresh_run_details(self) -> None:
        """Restate the run's totals, while anyone is reading them.

        Rewritten only when a sentence actually changed, and resized only
        when the wrapped line count moved: the panel refreshes on every
        engine report, and a rewrite-and-remeasure on each one would resize
        the card and shake the whole column for the length of a pass.
        """
        if not getattr(self, "_run_details_open", False):
            return
        lines = self._run_details_parts()
        plain = "\n".join("".join(text for text, _figure in line)
                          for line in lines)
        text = self._run_details_text
        if (plain == self._details_rendered
                and text.winfo_width() == self._details_measured_width):
            return
        self._details_rendered = plain
        text.configure(state="normal")
        text.delete("1.0", "end")
        for index, line in enumerate(lines):
            if index:
                text.insert("end", "\n")
            for part, figure in line:
                text.insert("end", part, "figure" if figure else "")
        text.configure(state="disabled")
        # Height in display lines: a sentence that wraps takes two of
        # them, and a height counted in sentences clipped the last
        # sentence out of the box. Set only when the count moved -- the
        # set itself relays everything beneath the card.
        try:
            if text.winfo_ismapped():
                text.update_idletasks()
                self._details_measured_width = text.winfo_width()
                display = text.count("1.0", "end", "displaylines")
                if isinstance(display, tuple):
                    display = display[0]
                if display and int(display) != int(text.cget("height")):
                    text.configure(height=max(1, int(display)))
        except tk.TclError:
            pass

    # How long transcription's early estimates run high while the model
    # warms up, and so how long the card's figure holds back after the
    # pass begins. The speaker pass's estimate arrives already gated by
    # the engine and needs no second gate.
    _ETA_WARMUP_TRANSCRIBE = 20.0
    # How long a calibrated whole-file promise outranks the engine's own
    # estimate at the start of a pass: thirty seconds of early-pass rate
    # can pull a sound promise down minutes, only for honesty to push it
    # back up. Only a drop is gated; a genuine slip still raises it.
    _CAL_HOLD_S = 60.0

    # What the pane says for each stage of the speaker pass.
    _SPEAKER_STEP_NOTES = {
        "segmentation": "Identifying the speakers — reading the audio…",
        "embeddings": "Identifying the speakers — matching the voices…",
    }
    # How long the throughput figure watches its own samples before the
    # first publish; the earliest readings carry the model's warm-up.
    _HOUR_TAKES_WARMUP = 30.0

    def _phase_group(self, phase: str) -> str:
        return ("speaker" if phase in presenter.SPEAKER_PHASES
                else "transcribe")

    def _stored_hour_takes_s(self) -> Optional[float]:
        """The transcription pace the config remembers, or None."""
        rate = self._cal_rates.get("transcribe")
        return 3600.0 / rate if rate else None

    def _stored_hour_all_s(self) -> Optional[float]:
        """The whole-pipeline pace the config remembers, or None."""
        rate_t = self._cal_rates.get("transcribe")
        rate_d = self._cal_rates.get("diarize")
        if not self._run_diarize or not rate_t or not rate_d:
            return None
        return 3600.0 * (1.0 / rate_t + 1.0 / rate_d)

    def _speaker_share(self) -> Optional[float]:
        """The speaker pass's measured share of a file's wall time.

        None until both passes have a measured rate, which keeps a first
        run's headline on the even split.
        """
        rate_t = self._cal_rates.get("transcribe")
        rate_d = self._cal_rates.get("diarize")
        if not rate_t or not rate_d:
            return None
        return rate_t / (rate_t + rate_d)

    def _surface_phase(self) -> str:
        """The phase the banner and the running row name.

        "preparing" converts the audio for the pass that follows it, so a
        speaker run's surfaces name that pass rather than flashing
        "Transcribing" for the second the conversion takes. getattr:
        harness tests borrow the row renderer without the app's __init__.
        """
        phase = getattr(self, "_current_phase_code", "")
        if phase == "preparing" and getattr(self, "_run_diarize", False):
            return "identifying_speakers"
        return phase

    def _note_phase(self, phase: str) -> None:
        """Record the engine's phase and move every surface that follows it.

        The banner and the running row name the phase; the eta smoother
        starts a fresh figure when one pass hands over to the next, so the
        speaker pass's estimate is never averaged into transcription's.
        """
        if not phase or phase == self._current_phase_code:
            return
        self._current_phase_code = phase
        group = self._phase_group(phase)
        if group != self._eta_phase_group:
            self._eta_phase_group = group
            self._eta_smoother.reset(
                warmup=(0.0 if group == "speaker"
                        else self._ETA_WARMUP_TRANSCRIBE))
            self._last_file_eta_s = None
            self._last_file_eta = None
            # The finished pass's "left identifying speakers" line must not
            # outlive the pass — the next progress event can be seconds
            # away while the new pass warms up.
            if not self._ack_pending and not self._run_paused:
                self._run_time_left_var.set(self._time_left_text())
        if self._run_active():
            word = presenter.running_banner_word(self._surface_phase())
            self._update_banner("running", word)
            self._run_stage_var.set(word)
            if self._current_file_path:
                self.set_tree_row(self._current_file_path)

    def _render_run_progress(self, payload: dict) -> None:
        """Draw one file's progress on the run card.

        The single point where the engine's per-pass percentages become
        the one figure the card leads with; the bar follows that figure.
        How the passes weigh into it is the run's own choice, fixed at
        Start — a checkbox toggled mid-run must not reshape the figure of
        the pass already under way.
        """
        phase = payload.get("phase", "")
        percent = payload.get("percent", 0.0)
        whole = presenter.file_percent(phase, percent, self._run_diarize,
                                       self._speaker_share())
        self._run_pct_var.set(f"{whole:.0f}%")
        self._current_file_pct = whole
        # The raw per-pass figure, for the reveal's endgame backstop.
        self._last_pass_pct = percent
        # The one writer on this bar. A second one working from the raw
        # per-pass figure would land after the animation started here and
        # swing the bar between the two for the length of the pass.
        self._smooth_set_progress(self.current_progress, whole)
        # While a Pause or Cancel is in flight the line carries the
        # acknowledgment; a progress event must not talk over it.
        if not self._ack_pending:
            self._run_time_left_var.set(self._time_left_text())

    def _show_run_paused(self, paused: bool) -> None:
        """Show the whole window that the run is holding.

        The figures do not move — the run is where it was, and says so when
        it resumes — but everything that carries the run's colour takes the
        amber, down to the row of the file being held. A bar left blue while
        frozen at 42% reads as work still going on.
        """
        self._run_paused = paused
        self._run_time_left_var.set(self._time_left_text(paused=paused))
        rail = C.STATUS_PAUSED_RAIL if paused else self.CLR_RUNNING_ACCENT
        figure = self.CLR_PAUSED_FG if paused else self.CLR_RUNNING_FG
        self._run_card_edge.configure(background=rail)
        self._run_pct_label.configure(foreground=figure)
        self.current_progress.configure(
            style="Paused.Horizontal.TProgressbar" if paused
            else "Horizontal.TProgressbar")
        # The pair follows the engine's own report, not only the click that
        # asked for it — but a run already told to stop after this file has
        # nothing left for either button to do.
        self._show_pause_or_resume(
            paused, enabled=not self._session.stop_requested)
        # The row of the file being held says so too; the rest are untouched.
        if self._current_file_path:
            self.set_tree_row(self._current_file_path)

    def _run_figures(self) -> tuple:
        """The five figures the Details sentences are built from."""
        done = self._batch_audio_done + getattr(
            self, "_batch_audio_done_current", 0.0)
        total = self._run_audio_total()
        working = self._elapsed(self._batch_wall_start)
        words = presenter.duration_words
        # The pace sentence speaks from the config's rates until this
        # run's own measurement takes over — a card promising the file
        # from stored rates must not sit over "Measuring…" for a pace it
        # already knows.
        hour = self._hour_takes_s()
        hour_all = self._hour_takes_all_s()
        if hour is None:
            hour = self._stored_hour_takes_s()
            hour_all = self._stored_hour_all_s()
        return (
            words(done) if done > 0 else None,
            words(total) if total > 0 else None,
            words(self._batch_remaining_s()),
            words(working) if working > 0 else None,
            words(hour),
            words(hour_all),
        )

    def _transcribe_wall(self) -> float:
        """Wall seconds this run has spent transcribing, pauses excluded."""
        return self._transcribe_wall_done + self._transcribe_wall_current

    def _hour_takes_s(self) -> Optional[float]:
        """Seconds this computer takes to transcribe an hour of audio.

        Transcription wall time only: the speaker pass in the denominator
        turned this figure into "30 hours" on a card labelled
        "transcribes". Silent until a sample worth trusting exists, then
        smoothed — audio arrives in batches while the clock runs even, so
        the raw ratio wobbles a few minutes either way between batches.
        """
        done = self._batch_audio_done + getattr(
            self, "_batch_audio_done_current", 0.0)
        wall = self._transcribe_wall()
        raw = 3600.0 * wall / done if done >= 30.0 and wall >= 10.0 else None
        return self._hour_takes_smoother.update(time.monotonic(), raw)

    def _hour_takes_all_s(self) -> Optional[float]:
        """The same figure over both passes, for a run labelling speakers.

        Stated beside the transcription pace so the two cannot read as one
        promise: an hour of audio with speaker identification on costs
        roughly twice the transcription alone. Each pass's rate is priced
        over the audio that pass has actually covered — the speaker pass
        finishes a file's audio before transcription starts on it, and
        dividing its clock by transcription's progress made the figure
        open several times too high.
        """
        if not self._run_diarize:
            return None
        t_wall = self._transcribe_wall()
        t_audio = self._batch_audio_done + getattr(
            self, "_batch_audio_done_current", 0.0)
        d_wall = self._diarize_wall_done + self._diarize_wall_current
        d_audio = self._batch_audio_done
        if (self._phase_group(self._current_phase_code) == "transcribe"
                and self._current_file_path):
            # The current file's speaker pass is behind it, so its whole
            # length counts as identified audio.
            d_audio += self.file_durations.get(
                self._current_file_path) or 0.0
        raw = None
        if (t_audio >= 30.0 and t_wall >= 10.0
                and d_audio >= 30.0 and d_wall >= 10.0):
            raw = 3600.0 * (t_wall / t_audio + d_wall / d_audio)
        return self._hour_all_smoother.update(time.monotonic(), raw)

    def _batch_remaining_s(self) -> Optional[float]:
        """Seconds left for the whole run, or None while it cannot say.

        The current file's share is the same figure the headline shows,
        so the two can never contradict each other; the queued files are
        priced at the measured rates when they exist, at the run's own
        overall rate otherwise — and not at all while any part of the
        answer is missing.
        """
        file_left = self._calibrated_file_remaining_s()
        if file_left is None:
            if self._current_phase_code in presenter.SPEAKER_PHASES:
                return None
            file_left = self._last_file_eta_s
        if file_left is None:
            return None
        queued = sum((self.file_durations.get(p) or 0.0)
                     for p in self._queue.run_files()
                     if self.file_status.get(p, QUEUED) == QUEUED)
        if queued <= 0:
            return file_left
        rate_t = self._cal_rates.get("transcribe")
        rate_d = self._cal_rates.get("diarize")
        if rate_t and (not self._run_diarize or rate_d):
            per_second = 1.0 / rate_t + (1.0 / rate_d
                                         if self._run_diarize else 0.0)
            return file_left + queued * per_second
        rate = self._overall_rate()
        if not rate:
            return None
        return file_left + queued / rate

    def _overall_rate(self) -> Optional[float]:
        """Audio seconds per working wall second, both passes, this run."""
        done = self._batch_audio_done + getattr(
            self, "_batch_audio_done_current", 0.0)
        wall = (self._transcribe_wall() + self._diarize_wall_done
                + self._diarize_wall_current)
        if done < 30.0 or wall < 10.0:
            return None
        return done / wall

    def _calibrated_file_remaining_s(self) -> Optional[float]:
        """Whole-file seconds left, from this machine's measured pace.

        The engine's own estimate covers only the pass in hand; the rates
        measured on earlier runs price the passes still to come, so the
        headline can promise the file rather than the pass — from the
        moment Start is pressed. None until a rate exists for every pass
        this run owes, which keeps the first-ever run on the honest
        pass-scoped wording.
        """
        path = self._current_file_path
        if not path:
            run_files = self._queue.run_files()
            path = run_files[0] if run_files else None
        dur = self.file_durations.get(path or "")
        rate_t = self._cal_rates.get("transcribe")
        rate_d = self._cal_rates.get("diarize")
        if not dur or not rate_t or (self._run_diarize and not rate_d):
            return None
        phase = self._current_phase_code
        in_speaker = phase in presenter.SPEAKER_PHASES
        # The speaker pass is owed until this file's pass has run. Its own
        # working clock is the evidence — it survives into the phases that
        # follow, where the phase name alone would re-bill a finished pass.
        speaker_owed = (self._run_diarize
                        and (in_speaker or not self._diarize_wall_current)
                        and not self._transcribe_wall_current)
        remaining = 0.0
        if speaker_owed:
            rated = max(0.0, dur / rate_d - self._diarize_wall_current)
            if in_speaker and self._last_file_eta_s is not None:
                remaining += (max(self._last_file_eta_s, rated)
                              if self._diarize_wall_current
                              < self._CAL_HOLD_S
                              else self._last_file_eta_s)
            else:
                remaining += rated
            remaining += dur / rate_t
        elif self._last_file_eta_s is not None:
            rated = max(0.0, dur / rate_t - self._transcribe_wall_current)
            remaining += (max(self._last_file_eta_s, rated)
                          if self._transcribe_wall_current < self._CAL_HOLD_S
                          else self._last_file_eta_s)
        else:
            remaining += max(0.0, dur / rate_t
                             - self._transcribe_wall_current)
        return remaining

    def _time_left_text(self, paused: bool = False) -> str:
        """The card's line: the whole file when the pace is known, the
        pass in hand when it is not."""
        whole = self._calibrated_file_remaining_s()
        if whole is not None:
            return presenter.time_left_line(
                presenter.duration_words(whole), paused=paused)
        return presenter.time_left_line(
            presenter.duration_words(self._last_file_eta_s), paused=paused,
            phase=self._current_phase_code)

    def _record_measured_rates(self) -> None:
        """Fold this run's measured pace into the config's rates.

        Blended half-and-half with what was stored, so one unusual run
        cannot swing the estimate and a hardware change converges within
        a few runs. Only samples long enough to mean something count.
        """
        audio = self._batch_audio_done
        if audio < 60.0:
            return
        changed = False
        if self._transcribe_wall_done > 15.0:
            rate = audio / self._transcribe_wall_done
            old = self._cal_rates.get("transcribe")
            self._cal_rates["transcribe"] = ((old + rate) / 2.0 if old
                                             else rate)
            changed = True
        if self._run_diarize and self._diarize_wall_done > 15.0:
            rate = audio / self._diarize_wall_done
            old = self._cal_rates.get("diarize")
            self._cal_rates["diarize"] = ((old + rate) / 2.0 if old
                                          else rate)
            changed = True
        if changed:
            self.config_data["measured_rates"] = dict(self._cal_rates)
            self.save_config()

    def _run_details_parts(self) -> List[list]:
        """The sentences behind Details, chosen by where the run stands.

        The speaker pass has no transcription figures to state, so it
        opens with what is known; a finished run settles on one line of
        record.
        """
        if not self._run_active():
            audio = self._batch_audio_done
            if audio > 0 and self._last_job_wall > 0:
                return presenter.run_settled_parts(
                    presenter.duration_words(audio),
                    presenter.duration_words(self._last_job_wall))
            if self._last_job_wall > 0:
                # Ended before anything was transcribed: how long it ran
                # is the record there is.
                return presenter.run_cancelled_parts(
                    presenter.duration_words(self._last_job_wall))
        lines = []
        if (self._run_active()
                and self._current_phase_code in presenter.SPEAKER_PHASES):
            file_audio = self.file_durations.get(
                self._current_file_path or "")
            lines += presenter.speaker_pass_parts(
                presenter.duration_words(file_audio))
        lines += presenter.run_details_parts(
            *self._run_figures(),
            measuring=(self._run_active()
                       and self._stored_hour_takes_s() is None))
        return lines  # the figures tuple and the presenter move together

    def _run_details_lines(self) -> List[str]:
        """The same sentences as plain text."""
        return ["".join(text for text, _figure in line)
                for line in self._run_details_parts()]

    def _run_audio_total(self) -> float:
        """Seconds of audio this run covers, as things stand.

        The same files :meth:`run_total` counts, measured from the durations
        probed when they were added — so the figure is whole from the first
        second rather than one that grows as each file starts. Never less
        than the audio already transcribed: a file removed after it finished
        leaves the queue, not the total.
        """
        listed = sum(self.file_durations.get(p) or 0.0
                     for p in self._queue.run_files())
        return max(listed, self._batch_audio_done)

    def _refresh_run_total(self) -> None:
        """Re-point the run's "n of N" at the current total."""
        if not self._run_active():
            return
        self._current_file_total = self.run_total()
        self._refresh_run_subtitle()
        # The queue can grow or shrink mid-run, and with it whether a
        # graceful stop means anything.
        self._update_stop_button_visibility()

    def _file_elapsed(self, path_str: Optional[str]) -> float:
        """Seconds spent on one file, excluding any pause that fell inside it."""
        if not path_str or path_str not in self._file_wall_starts:
            return 0.0
        return self._elapsed(self._file_wall_starts[path_str],
                             self._file_paused_starts.get(path_str, 0.0))

    def _paused_now(self) -> float:
        """Total seconds this run has spent paused, including a pause in
        progress. The session keeps the canonical clock."""
        return self._session.paused_now()

    def _elapsed(self, started_at: float, paused_at_start: float = 0.0) -> float:
        """Seconds of real work since *started_at*, excluding paused time."""
        return self._session.elapsed(started_at, paused_at_start)

    def _folder_scan_active(self) -> bool:
        """Single source of truth for "a folder scan is in progress"."""
        return bool(self._folder_scan_thread
                    and self._folder_scan_thread.is_alive())

    def _update_add_button_state(self) -> None:
        """Own the Add folder button's label and enabled state.

        A scan is the one thing that holds it: the button names the scan
        while one is going, and a second scan started on top of the first
        would leave that label with no owner. A run does not hold it \u2014 files
        may be added while one is going.
        """
        scanning = self._folder_scan_active()
        self._btn_add_folder.configure(
            text="\u231b Scanning\u2026" if scanning else "Add folder")
        self._set_button_enabled(self._btn_add_folder, not scanning)

    def _set_run_locked(self, locked: bool) -> None:
        """Freeze/unfreeze every control that must not be used mid-run.

        One owner for the whole set. Clear, Remove and the Settings dialog
        all answer to this method rather than deciding for themselves, so
        they cannot disagree.

        Adding is not in the set: a run reads its own count off the queue, so
        a file added mid-batch joins it. Only the destructive controls freeze.
        """
        self._run_locked = locked
        self._update_queue_button_state()
        self._update_move_button_state()
        self._update_add_button_state()
        self._set_dialog_locked(locked)

    def _set_dialog_locked(self, locked: bool) -> None:
        """Show the settings as the run has fixed them, or free them again.

        The window opens during a run — a user checking what is running
        should not be turned away — so the values the run took are shown
        and cannot be edited until it finishes. The subtitle stays: it
        says what the window is for, which a run does not change.
        """
        note = getattr(self, "_adv_locked_note", None)
        if note is None:
            return
        if locked and not note.winfo_manager():
            note.pack(fill="x", padx=self._s(20), pady=(self._s(8), 0),
                      after=self._adv_header)
        elif not locked and note.winfo_manager():
            note.pack_forget()
        fg = C.TEXT_DISABLED if locked else C.ACCENT
        rule = C.BORDER_LIGHT if locked else C.CHIP_UNDERLINE
        cursor = "" if locked else "hand2"
        for phrase, chevron, chev_id, underline in self._chip_parts.values():
            try:
                phrase.configure(foreground=fg, cursor=cursor)
                chevron.itemconfigure(chev_id, fill=fg)
                chevron.configure(cursor=cursor)
                underline.configure(background=rule, cursor=cursor)
            except tk.TclError:
                pass
        for widget, free in self._adv_inputs:
            try:
                widget.configure(state="disabled" if locked else free)
            except tk.TclError:
                pass
        # Handed back free, a control the engine ignores is taken back.
        self._apply_engine_settings()

    def _update_queue_button_state(self) -> None:
        """Enable/disable Remove and Clear based on selection and queue state."""
        has_files = bool(self.file_paths)
        has_selection = bool(self.file_tree.selection())
        is_running = self._run_active()
        # Remove stays available during a run — only the rows the run already
        # has in hand are off limits, so the button goes dead only when those
        # rows are the entire selection. The idle path stays O(1).
        can_remove = has_selection
        if has_selection and is_running:
            can_remove = bool(self._removable_selection())
        self._set_button_enabled(self._btn_remove, can_remove)
        self._set_button_enabled(self._btn_clear, has_files and not is_running)

    def _flash_rows(self, paths: list, color: str = C.HIGHLIGHT_FLASH, duration: int = 350) -> None:
        """Briefly highlight moved rows for visual feedback."""
        for path_str in paths:
            item_id = self.file_items.get(path_str)
            if item_id and self.file_tree.exists(item_id):
                tags = list(self.file_tree.item(item_id, "tags"))
                if "flash" not in tags:
                    tags.append("flash")
                    self.file_tree.item(item_id, tags=tuple(tags))
        self.after(duration, self._clear_flash)

    def _clear_flash(self) -> None:
        """Remove flash highlight from all rows."""
        for item_id in self.file_tree.get_children():
            tags = self.file_tree.item(item_id, "tags")
            if "flash" in tags:
                new_tags = tuple(t for t in tags if t != "flash")
                self.file_tree.item(item_id, tags=new_tags)

    def _wire_readiness_checks(self) -> None:
        """Set up traces so _check_readiness fires whenever relevant state changes."""
        for var in (self.backend_var, self.model_var, self.output_dir_var,
                    self.beam_size_var, self.batch_size_var,
                    self.diarize_var, self.num_speakers_var):
            var.trace_add("write", lambda *_: self._check_readiness())
        for fmt_var in self.format_vars.values():
            fmt_var.trace_add("write", lambda *_: self._check_readiness())
        # The plan card states these same choices, so it follows them. The
        # task belongs here because the Language row names the translation:
        # a chip that states a choice has to follow it.
        for var in (self.language_var, self.task_var, self.speed_preset_var,
                    self.diarize_var, self.num_speakers_var,
                    self.output_dir_var, self.model_var):
            var.trace_add("write", lambda *_: self._refresh_plan_card())
        for fmt_var in self.format_vars.values():
            fmt_var.trace_add("write", lambda *_: self._refresh_plan_card())
        # Vars restored from config are set before these traces exist, so
        # seed the card from the values it already holds.
        self._refresh_plan_card()
        # When advanced params change manually, detect if they still match a preset
        for var in (self.beam_size_var, self.batch_size_var):
            var.trace_add("write", lambda *_: self._sync_preset_from_values())
        self.vad_var.trace_add("write", lambda *_: self._sync_preset_from_values())
        self.condition_on_previous_text_var.trace_add("write", lambda *_: self._sync_preset_from_values())

    def _check_readiness(self) -> None:
        """Evaluate whether the app is ready to start, update label and button state.

        The run guard reads `_run_locked` rather than `_run_active()`, as the
        Add folder button does: the lock is released the moment the run is
        logically over, while the worker thread can still be tearing down —
        and the Start button has to come back with the lock, because nothing
        re-fires this check afterwards.
        """
        if self._recording_active():
            return  # don't overwrite the controls dictation is holding
        if self._run_locked:
            return  # don't overwrite the controls a live run is holding

        issues: List[str] = []

        if getattr(self, "_no_engine_installed", False):
            issues.append("No transcription engine installed — "
                          "run: pip install faster-whisper")
        if not self.file_paths:
            issues.append("No audio files added")
        if not self.model_var.get() or not self.model_map.get(self.model_var.get(), ""):
            issues.append("No model selected")
        if not self.output_dir_var.get().strip():
            issues.append("No output folder")
        if not any(v.get() for v in self.format_vars.values()):
            issues.append("No output format selected")

        beam_text = self.beam_size_var.get()
        try:
            if int(beam_text) < 1:
                issues.append("Beam size must be >= 1")
        except (ValueError, TypeError):
            issues.append("Beam size must be an integer")

        batch_text = self.batch_size_var.get()
        try:
            bs = int(batch_text)
            if bs < 0:
                issues.append("Batch size must be >= 0")
        except (ValueError, TypeError):
            issues.append("Batch size must be an integer")

        # Belt-and-braces: the checkbox is hidden and forced off when the
        # engine is absent, so this only fires on programmatic mutation.
        if self.diarize_var.get() and not _HAS_PYANNOTE:
            issues.append("Speaker identification requires pyannote.audio "
                          "(not installed)")
        try:
            if int(self.num_speakers_var.get()) < 0:
                issues.append("Number of speakers must be >= 0")
        except (ValueError, TypeError):
            issues.append("Number of speakers must be an integer")

        if issues:
            self.readiness_var.set(" · ".join(issues))
            self._set_button_enabled(self.start_button, False)
        else:
            self.readiness_var.set("")
            self._set_button_enabled(self.start_button, True)
        # The plan card states the same answer in words, beside the button.
        # Last, and inside this method, so every input that can disable Start
        # updates both — the two early returns above skip it as well, which
        # is what keeps a run's or a dictation's hold on the controls from
        # being described away.
        self._refresh_plan_card()

    def _sync_preset_from_values(self) -> None:
        """Update the preset dropdown to reflect whether current values match a preset."""
        detected = self._detect_preset_from_values()
        if detected != self.speed_preset_var.get():
            self.speed_preset_var.set(detected)

    def _populate_backends(self) -> None:
        """Fill the engine list from what is on the path.

        Located, not imported — this runs while the window is still waiting
        to be drawn, and the registry only finds each engine's package. The
        list keeps the registry's order, so with nothing saved the
        recommended engine is the one selected. The fine-tune controls
        follow the engine this settles on, as they do every later change
        of it.
        """
        backends = [engine.name for engine in engines.installed_engines()]
        # No engine present: keep every engine listed so the combobox is not
        # empty, but remember it so _check_readiness can say so instead of
        # letting Start fail with an ImportError traceback mid-run.
        self._no_engine_installed = not backends
        if not backends:
            backends = engines.engine_names()

        self.backend_combo["values"] = backends
        preferred = self.config_data.get("last_backend")
        self.backend_var.set(preferred if preferred in backends else backends[0])
        self._apply_engine_settings()

    # --- Card colors ---
    _CARD_SELECTED_BG = C.CARD_SELECTED_BG
    _CARD_SELECTED_BORDER = C.CARD_SELECTED_BORDER
    _CARD_HOVER_BG = C.CARD_HOVER_BG
    _CARD_DEFAULT_BG = C.CARD_DEFAULT_BG
    _CARD_DEFAULT_BORDER = C.CARD_DEFAULT_BORDER
    _CARD_RECOMMENDED_BG = C.CARD_RECOMMENDED_BG

    def refresh_models(self) -> None:
        """Rebuild model_map and model card widgets.

        Deduplicates models: if a model exists both locally and in the hub list,
        show it once with source='local'.  Hub-only models show source='hub'.
        """
        backend = self.backend_var.get()
        lang = self.language_var.get().strip()
        self.model_map = {}
        self.model_langs = {}
        self.model_sources = {}

        # Phase 1: collect raw data. Language affinity is read off each
        # model's identity here, while it is still in hand.
        # local_raw: {friendly_name -> (label, actual_path, lang)}
        # hub_raw:   {friendly_name -> (label, repo, lang)}
        local_raw: dict[str, tuple[str, str, Optional[str]]] = {}
        hub_raw: dict[str, tuple[str, str, Optional[str]]] = {}

        engine = engines.engine_named(backend)
        extra_roots = self.config_data.get("extra_model_roots", [])
        for name, spec, path in engine.detect_local_models(extra_roots):
            label = friendly_label(name, "local", path)
            # The dedup key is the display name the label leads with
            friendly, _, _ = parse_model_label(label)
            local_raw[friendly] = (label, spec, model_lang(name))
        for spec in engine.hub_models:
            label = friendly_label(spec, "hub")
            friendly, _, _ = parse_model_label(label)
            # Only add hub entry if not already local
            if friendly not in local_raw:
                hub_raw[friendly] = (label, spec, model_lang(spec))

        # Phase 2: build deduplicated entry list
        # Each entry: (label, source) where source is "local" or "hub"
        entries: list[tuple[str, str]] = []
        for _key, (label, actual, mlang) in local_raw.items():
            self.model_map[label] = actual
            self.model_langs[label] = mlang
            self.model_sources[label] = "local"
            entries.append((label, "local"))
        for _key, (label, repo, mlang) in hub_raw.items():
            self.model_map[label] = repo
            self.model_langs[label] = mlang
            self.model_sources[label] = "hub"
            entries.append((label, "hub"))

        # Sort: language-matching first, then multilingual, then others
        def _lang_sort_key(entry: tuple) -> tuple:
            mlang = self.model_langs.get(entry[0])
            if mlang == lang:
                return (0, entry[0].lower())
            if mlang is None:
                return (1, entry[0].lower())
            return (2, entry[0].lower())

        entries.sort(key=_lang_sort_key)

        all_labels = [e[0] for e in entries]
        self.model_labels = all_labels

        # A selection can stop existing under the user: finishing a download
        # turns a "[hub]" label into a "[local]" one, so the label held here is
        # no longer among the offered ones. Re-pick the recommendation for the
        # language rather than whatever sorts first — a model this version has
        # retired may still be on disk, and alphabetical order is happy to
        # choose it.
        if all_labels:
            current = self.model_var.get()
            if current not in all_labels:
                rec_name = recommended_display_name(lang)
                preferred = [label for label in all_labels
                             if rec_name and rec_name in label]
                self.model_var.set(preferred[0] if preferred else all_labels[0])
        else:
            self.model_var.set("")

        logger.debug("Model list refreshed for backend: %s", backend)

    def choose_output_dir(self) -> None:
        initial = self.output_dir_var.get() or str(Path.home())
        path = filedialog.askdirectory(initialdir=initial)
        if path:
            self.output_dir_var.set(path)


    def add_files(self) -> None:
        # Build the filter straight from AUDIO_EXTENSIONS, so the dialog offers
        # exactly the formats the app accepts and cannot drift out of sync.
        audio_patterns = " ".join(f"*{ext}" for ext in sorted(AUDIO_EXTENSIONS))
        files = filedialog.askopenfilenames(
            title="Select audio or video files",
            filetypes=[("Audio/video", audio_patterns), ("All files", "*.*")],
        )
        if files:
            self._append_files(list(files))

    def add_folder(self) -> None:
        """Scan a folder tree for supported files and queue what it finds.

        The walk runs on a background thread so the window stays responsive on
        large trees, and the button reports that a scan is in progress.
        """
        if self._folder_scan_active():
            # Asked before the dialog rather than after it, so a second click
            # cannot collect a folder from the user and then discard it.
            return
        folder = filedialog.askdirectory(initialdir=str(Path.home()))
        if not folder:
            return
        self._folder_scan_thread = threading.Thread(
            target=self._folder_scan_worker, args=(folder,), daemon=True)
        self._folder_scan_thread.start()
        self._update_add_button_state()

    def _folder_scan_worker(self, root: str) -> None:
        """Background thread: walk *root* and report the matching paths.

        Touches no widget and schedules no callback; the result travels back
        on the event queue, the same channel every other background result
        uses.
        """
        found: List[str] = []
        try:
            for child in Path(root).rglob("*"):
                try:
                    if child.is_file() and child.suffix.lower() in AUDIO_EXTENSIONS:
                        found.append(str(child))
                except OSError:
                    # An unreadable entry is skipped; the walk continues.
                    logger.debug("Skipped unreadable entry %s", child, exc_info=True)
        except Exception:
            logger.warning("Folder scan failed for %s", root, exc_info=True)
        self.post_event("folder_scan_done", files=found, root=root)

    def _append_files(self, new_files: List[str]) -> Optional[int]:
        """Add *new_files* to the queue. Returns how many were added.

        Works while a run is going. The run's "n of N" is read off the queue
        each time it is drawn, so a file arriving mid-batch joins the total
        instead of leaving the count quoting the queue as it was at Start.
        """
        was_empty = len(self.file_paths) == 0
        existing = set(self.file_paths)
        added = 0
        for f in new_files:
            # Normalize path separators so file_paths always uses OS-native
            # format.  tkinter's filedialog on Windows returns forward-slash
            # paths (C:/…) while Path(...) normalises to backslashes (C:\…).
            # One spelling per file is what keeps the queue, the row map, the
            # durations and the errors all keyed alike.
            f = str(Path(f))
            if f not in existing:
                self._queue.add(f)
                existing.add(f)
                added += 1
        if added:
            # The last run's outcome — its result, and the reason it stopped
            # — describes a queue this one no longer is.
            self._hide_result_card()
        if new_files and added == 0:
            # Everything was a duplicate — say so visibly (the log pane may
            # not be shown yet, see add_folder).
            if len(new_files) == 1:
                dup_msg = "That file is already in the queue."
            else:
                dup_msg = f"All {len(new_files)} selected files are already in the queue."
            # Deferred, not direct: drag-and-drop reaches this too, and a modal
            # inside the <<Drop>> handler blocks the drag source.
            self._notify_no_files(dup_msg)
        self.refresh_file_tree()
        self.update_overall_summary()
        # A run in progress now covers one more file, so what it says about
        # itself has to be re-read before the next event repeats the old
        # figure.
        self._refresh_run_total()
        self._refresh_queue_subtitle(added=added)
        self._update_contextual_banner()
        self._update_queue_button_state()
        skipped = len(new_files) - added
        if added and skipped:
            self.log(f"Added {plural(added, 'file')}, "
                     f"skipped {skipped} already in the queue.")
        elif added:
            self.log(f"Added {plural(added, 'file')}.")
        # added == 0 is already covered by the duplicate dialog above; logging
        # "Added 0 file(s)." underneath it just contradicted the dialog.
        # Auto-fill output folder from first file's parent directory
        if was_empty and self.file_paths and not self.output_dir_var.get().strip():
            first_parent = str(Path(self.file_paths[0]).parent)
            self.output_dir_var.set(first_parent)
            self.log(f"Output folder set to: {first_parent}")
        # Probe durations in background to keep UI responsive
        # Normalize paths so probe results match file_items / file_paths keys
        to_probe = [str(Path(f)) for f in new_files if str(Path(f)) not in self.file_durations]
        if to_probe:
            threading.Thread(target=self._probe_durations_bg, args=(list(to_probe),), daemon=True).start()
        return added

    def _probe_durations_bg(self, paths: List[str]) -> None:
        """Probe audio durations in a background thread; post results via event queue."""
        for path_str in paths:
            dur = probe_duration_seconds(Path(path_str))
            # Posted either way. A probe that found nothing is the only sign
            # the queue gets that a file cannot be transcribed, and a row that
            # simply never updated is indistinguishable from one still being
            # measured.
            self.event_queue.put(("file_duration", {"path": path_str, "duration": dur}))

    @staticmethod
    def _status_tag(status: str) -> str:
        """The Treeview tag that colours a row at status *status*.

        One tag per status the row can show, and anything else falls back to
        the queued colour rather than leaving the row untagged.
        """
        return (status if status in (*STATUS_CODES, READING, UNREADABLE, PAUSED)
                else QUEUED)

    def _transcript_cell(self, path_str: str, status: str) -> str:
        """What *path_str*'s Transcript column offers."""
        return presenter.transcript_action(
            status, has_outputs=bool(self.file_outputs.get(path_str)))

    def _shown_status(self, path_str: str) -> str:
        """The status a row displays, which is not always the one it holds.

        A finished row whose transcript is on screen says Reading instead —
        the queue's status is unchanged; what moved is the display. The word
        and the colour both read this, so they can never disagree.
        """
        status = self.file_status.get(path_str, QUEUED)
        if status == DONE and path_str == self._reading_path:
            return READING
        if (status == RUNNING
                and getattr(self, "_ack_pending", None) == "cancelling"):
            return "cancelling"
        if status == RUNNING and getattr(self, "_run_paused", False):
            return PAUSED
        if status == QUEUED and path_str in self.file_unreadable:
            return UNREADABLE
        return status

    def _row_cells(self, path_str: str) -> tuple:
        """One row's three value cells, each from the state that owns it: the
        probed duration, the queue's status, and the file's transcripts.
        """
        # getattr: harness tests borrow this method without the app's
        # __init__, the same allowance _shown_status makes.
        surface = getattr(self, "_surface_phase", None)
        phase = (surface()
                 if surface and path_str == getattr(
                     self, "_current_file_path", None)
                 else "")
        return (format_hms(self.file_durations.get(path_str)),
                presenter.status_text(self._shown_status(path_str), phase),
                self._transcript_cell(
                    path_str, self.file_status.get(path_str, QUEUED)))

    def _tree_file_display(self, name: str) -> str:
        """Elide a filename to the File column and give RTL names a proper
        bidi base — Treeview hard-clips mid-glyph and scrambles mixed
        Hebrew/digits/extension names otherwise. Display-only."""
        return bidi_name(self._elide_middle(name))

    def _elide_middle(self, name: str) -> str:
        """Middle-ellipsize a filename to fit the current File column width."""
        try:
            width = (int(self.file_tree.column("#0", "width"))
                     - self._row_image_width
                     - self._s(QUEUE_NAME_INSET_PX))
            if width <= 40:
                return name
            if not hasattr(self, "_tree_font"):
                import tkinter.font as tkfont
                self._tree_font = tkfont.Font(font=(SYSTEM_FONT, _fs(10)))
            f = self._tree_font
            if f.measure(name) <= width:
                return name
            # Keep the extension plus the stem's last characters so the
            # ellipsis never lands mid-number ("wav.8…." reads as garbage).
            stem, dot, ext = name.rpartition(".")
            if dot and stem and 0 < len(ext) <= 5:
                tail = stem[-4:] + "." + ext
            else:
                tail = name[-8:]
            head = name[:len(name) - len(tail)]
            while head and f.measure(head + "…" + tail) > width:
                head = head[:-1]
            return head + "…" + tail
        except Exception:
            return name

    def _reelide_tree_names(self) -> None:
        """Recompute File-column display names after a resize."""
        try:
            for path_str, item_id in self.file_items.items():
                if not self.file_tree.exists(item_id):
                    continue
                disp = self._tree_file_display(Path(path_str).name)
                if self.file_tree.item(item_id, "text") != disp:
                    self.file_tree.item(item_id, text=disp)
        except Exception:
            logger.debug("Tree name re-elision failed", exc_info=True)

    def refresh_file_tree(self) -> None:
        """Rebuild every row from the state that owns it."""
        for item in self.file_tree.get_children():
            self.file_tree.delete(item)
        self.file_items = {}
        for idx, path_str in enumerate(self.file_paths):
            item_id = self.file_tree.insert(
                "", "end",
                text=self._tree_file_display(Path(path_str).name),
                image=self._row_image(path_str),
                values=self._row_cells(path_str),
                tags=self._row_tags(path_str, idx))
            self.file_items[path_str] = item_id
        self._update_empty_state()
        # Rows changed: emptying the queue moves no view fraction, so the
        # bars have to be asked again rather than waiting for a scroll.
        self.sync_queue_bars()

    def set_tree_row(self, path_str: str, status: Optional[str] = None) -> None:
        """Record a row's new state and redraw it.

        A status goes to the queue, which is what the run reads, and the
        cells are composed from there — so the row can never carry a status
        the scheduler has not been told about. Called with no status, the
        row is simply redrawn from state that has moved on its own.
        """
        item_id = self.file_items.get(path_str)
        if not item_id or not self.file_tree.exists(item_id):
            return
        if status is not None:
            self._queue.set_status(path_str, status)
        self.file_tree.item(
            item_id, values=self._row_cells(path_str),
            image=self._row_image(path_str),
            tags=self._row_tags(path_str, self.file_tree.index(item_id),
                                self.file_tree.item(item_id, "tags")))

    def _row_tags(self, path_str: str, index: int, held=()) -> tuple:
        """Every tag one row carries: its status, where it sits, and what
        the pointer is doing to it.

        The status is not the whole of it. The alternating background
        follows the row's position and the highlight follows the pointer,
        so a redraw that wrote the status alone would take both off — and
        a row is redrawn whenever anything about it moves, down to its
        length arriving from the probe.
        """
        tags = [self._status_tag(self._shown_status(path_str))]
        if index % 2 == 1:
            tags.append("stripe")
        tags.extend(tag for tag in ("hover", "flash") if tag in held)
        return tuple(tags)

    def _on_tree_click(self, event) -> None:
        """A click in the Transcript column acts on the row it landed on.

        The column offers one thing per status, so the click does what that
        row's cell says: show a finished file's transcripts, or the reason
        one did not work.
        """
        row_id = self.file_tree.identify_row(event.y)
        if not row_id:
            return
        path_str = self._path_for_item(row_id)
        if not path_str:
            return
        status = self.file_status.get(path_str, QUEUED)
        if self.file_tree.identify_column(event.x) != TRANSCRIPT_COLUMN:
            # Anywhere else on a finished row: read what it produced.
            if status == DONE:
                self._open_transcript(path_str)
            return
        if status == FAILED:
            self._show_file_error(path_str)
        elif status == DONE:
            self._show_transcripts(path_str)

    def _hand_to_file_manager(self, target: Path, title: str, *,
                              select: bool = False) -> None:
        """Open *target* in the file manager, and say where it is if that
        fails. Selecting picks a file out inside its folder; otherwise the
        folder itself opens. One sentence for both, under the *title* that
        names what the user asked for.
        """
        folder = target.parent if select else target
        try:
            if select:
                reveal_path(target)
            else:
                _open_path(target)
        except Exception:
            logger.debug("Could not hand %s to the file manager", target,
                         exc_info=True)
            messagebox.showerror(
                title,
                "HebrewScribe could not hand this folder to the file "
                "manager. The transcripts are here:\n\n"
                f"{folder}",
                parent=self)

    def _show_transcripts(self, path_str: str) -> None:
        """Show one file's transcripts in the folder they were written to."""
        written = self.file_outputs.get(path_str)
        if not written:
            return
        self._hand_to_file_manager(Path(written[0]),
                                   "Could not show the transcripts",
                                   select=True)

    def remove_selected_files(self) -> None:
        selected = self.file_tree.selection()
        if not selected:
            return
        # Use file_items reverse lookup (item_id → path) so we match the
        # exact strings stored in file_paths, avoiding any normalisation
        # mismatch between treeview values and file_paths entries.
        item_to_path = {v: k for k, v in self.file_items.items()}
        selected_paths = {item_to_path[item] for item in selected if item in item_to_path}
        if not selected_paths:
            return
        blocked = selected_paths & self._active_file_paths()
        selected_paths -= blocked
        blocked_names = ", ".join(sorted(Path(p).name for p in blocked))
        if not selected_paths:
            messagebox.showinfo(
                "File in progress",
                f"Already picked up by the run and can't be removed: "
                f"{blocked_names}. Waiting files can be removed at any time; "
                f"use Cancel to stop the whole run.",
                parent=self)
            return
        self._queue.remove(selected_paths)
        # The error goes with the row. Left behind, it keeps the amber strip
        # on screen after a later run in which nothing failed.
        for path_str in selected_paths:
            self.file_errors.pop(path_str, None)
            self.file_outputs.pop(path_str, None)
            self.file_previews.pop(path_str, None)
            self.file_speakers.pop(path_str, None)
            self.file_unreadable.discard(path_str)
        self._refresh_failure_strip(self._failed_paths())
        self.refresh_file_tree()
        self._refresh_run_total()
        self._refresh_queue_subtitle()
        self.update_overall_summary()
        self._update_contextual_banner()
        self._update_queue_button_state()
        self.log(f"Removed {plural(len(selected_paths), 'file')}.")
        if blocked:
            self.log(f"Kept {blocked_names} \u2014 already picked up by the run.")

    def clear_files(self) -> None:
        # Defence in depth: button is disabled during transcription,
        # but guard against programmatic calls.
        if self._run_active():
            return
        # Clearing is a full session reset (queue + stats), which is broader
        # than the button label implies — confirm when the record of what ran
        # would be lost.
        counts = self._count_by_status()
        if (self._session_run_count > 0 or counts[DONE] > 0
                or counts[FAILED] > 0 or counts[CANCELLED] > 0):
            if not messagebox.askyesno(
                    "Clear session",
                    "Clear the file list and this session's statistics?",
                    parent=self):
                return
        self._queue.clear()
        self.file_errors.clear()
        self.file_outputs.clear()
        self._refresh_queue_subtitle()
        self.file_previews.clear()
        self.file_speakers.clear()
        self.file_unreadable.clear()
        # The panel goes with the queue: its text belongs to a file that is
        # no longer in the session, and nothing on screen would say so.
        self._reset_preview()
        self._hide_result_card()
        self.file_durations.clear()
        # Reset session accumulators — this is the explicit "start over"
        self._session_audio_total = 0.0
        self._session_wall_total = 0.0
        self._session_done_count = 0
        self._session_failed_count = 0
        self._session_run_count = 0
        # Revert the right pane to the onboarding idle panel — the run details
        # describe a session that no longer exists. Leave the recording
        # panel alone if it is the one currently shown.
        if self._run_details_frame.winfo_manager():
            self._run_details_frame.pack_forget()
            self._show_plan_card()
        self.refresh_file_tree()
        self.update_overall_summary()
        self._update_contextual_banner()
        self._update_queue_button_state()
        self.log("Cleared the session: file list and statistics.")

    def update_overall_summary(self, done: int = -1, failed: int = -1, running: int = -1) -> None:
        total = len(self.file_paths)
        self._check_readiness()
        if total == 0:
            self.overall_summary_var.set("0 files queued")
        else:
            # With no counts given, read them from the tree.
            cancelled = 0
            if done < 0 or failed < 0 or running < 0:
                counts = self._count_by_status()
                done = counts[DONE]
                failed = counts[FAILED]
                running = counts[RUNNING]
                cancelled = counts[CANCELLED]
            queued = max(0, total - done - failed - running - cancelled)
            dur_str = self._batch_duration_str()
            size_str = self._estimate_output_size_str()
            extra_parts = [x for x in (dur_str, size_str) if x]
            extra = f"  ({', '.join(extra_parts)})" if extra_parts else ""
            summary = f"Queued: {queued} | Done: {done} | Failed: {failed} | Running: {running}"
            if cancelled > 0:
                summary += f" | Cancelled: {cancelled}"
            self.overall_summary_var.set(summary + extra)
        # The plan card counts the same files and their audio, so it is
        # re-read on both paths — an emptied queue is the one the card
        # would otherwise go on describing.
        self._refresh_plan_card()

    def _known_audio_total(self) -> tuple:
        """The queue's audio as far as it has been probed: (seconds, whether
        every file has been). Lengths arrive one at a time from a background
        probe, so every line stating a total says the same partial figure and
        marks it the same way.
        """
        known = [self.file_durations[p] for p in self.file_paths
                 if self.file_durations.get(p)]
        return sum(known), len(known) == len(self.file_paths)

    def _batch_duration_str(self) -> str:
        """Return total audio duration of queued files as a formatted string, or '' if unknown."""
        total_sec, complete = self._known_audio_total()
        if not total_sec:
            return ""
        suffix = "" if complete else "+"
        return f"{format_hms(total_sec)}{suffix} audio"

    def _estimate_output_size_str(self) -> str:
        """Estimate total output file size based on audio duration and selected formats.

        Empirical ratios (bytes per audio-second) for Hebrew speech:
          txt: ~12 B/s (plain text, ~2-3 words/sec)
          srt: ~30 B/s (timestamps + indices + text)
          json: ~80 B/s (full metadata + segments)
        These are rough estimates -- actual size depends on speech density.
        """
        BYTES_PER_SEC = {"txt": 12, "srt": 30, "json": 80}
        total_sec, complete = self._known_audio_total()
        if not total_sec:
            return ""
        selected_formats = [fmt for fmt, var in self.format_vars.items() if var.get()]
        if not selected_formats:
            return ""
        bytes_total = sum(BYTES_PER_SEC.get(f, 20) * total_sec for f in selected_formats)
        # Built from the same partially-probed durations as _batch_duration_str,
        # so it carries the same "+" marker rather than looking authoritative.
        suffix = "" if complete else "+"
        if bytes_total < 1024:
            return f"~{bytes_total:.0f}{suffix} B"
        elif bytes_total < 1024 * 1024:
            return f"~{bytes_total / 1024:.0f}{suffix} KB"
        else:
            return f"~{bytes_total / (1024 * 1024):.1f}{suffix} MB"

    def _update_batch_duration_summary(self) -> None:
        """Refresh the summary line with updated duration info (called after duration probe)."""
        if not (self.worker_thread and self.worker_thread.is_alive()):
            self.update_overall_summary()

    def get_selected_model_spec(self) -> str:
        label = self.model_var.get()
        return self.model_map.get(label, "")

    def get_run_options(self) -> RunOptions:
        selected_formats = [fmt for fmt, var in self.format_vars.items() if var.get()]
        if not selected_formats:
            raise ValueError("Select at least one output format.")

        try:
            beam_size = int(self.beam_size_var.get())
        except ValueError:
            raise ValueError("Beam size must be an integer.")
        if beam_size < 1:
            raise ValueError("Beam size must be >= 1.")

        try:
            batch_size = int(self.batch_size_var.get())
        except ValueError:
            raise ValueError("Batch size must be an integer.")

        try:
            num_speakers = int(self.num_speakers_var.get())
        except ValueError:
            raise ValueError("Number of speakers must be an integer.")
        if num_speakers < 0:
            raise ValueError("Number of speakers must be >= 0.")

        return RunOptions(
            backend=self.backend_var.get(),
            model_spec=self.get_selected_model_spec(),
            output_dir=self.output_dir_var.get().strip(),
            language=self.language_var.get().strip(),
            task=self.task_var.get().strip(),
            device=self.device_var.get().strip(),
            compute_type=self.compute_type_var.get().strip(),
            beam_size=beam_size,
            vad_filter=self.vad_var.get(),
            condition_on_previous_text=self.condition_on_previous_text_var.get(),
            batch_size=batch_size,
            formats=selected_formats,
            diarize=self.diarize_var.get(),
            num_speakers=num_speakers,
            diarize_device=self.diarize_device_var.get().strip(),
            overwrite_outputs=self.overwrite_outputs_var.get(),
        )

    def validate_before_run(self) -> Optional[RunOptions]:
        if self._run_active():
            self._notify_run_busy("another one can't start.")
            return None
        if self._recording_active():
            self._notify_recording_busy("a transcription can't start.")
            return None
        if self._selftest_active():
            self._notify_selftest_busy("a transcription can't start.")
            return None

        # Re-run readiness check (defensive — button should already be disabled if issues exist)
        self._check_readiness()
        if self.readiness_var.get():
            messagebox.showerror("Not ready", self.readiness_var.get(), parent=self)
            return None
        if not self._confirm_first_download():
            return None

        try:
            opts = self.get_run_options()
        except Exception as e:
            messagebox.showerror("Invalid settings", str(e), parent=self)
            return None

        out_path = Path(opts.output_dir)
        # An ejected drive or a disconnected share raises here. Like every
        # other failure in this method, it is reported as a sentence.
        try:
            out_path.mkdir(parents=True, exist_ok=True)
            probe_output_dir(out_path)
        except OSError as e:
            messagebox.showerror(
                "Cannot write to the output folder",
                f"HebrewScribe could not use this folder:\n\n{out_path}\n\n"
                f"{e.strerror or e}\n\nChoose a different folder and try again.",
                parent=self)
            return None

        engine = engines.engine_named(opts.backend)
        if engine.needs_ffmpeg_on_path and not ffmpeg_available():
            messagebox.showwarning(
                "FFmpeg not found",
                f"{engine.name} usually needs FFmpeg available in PATH.\n\n"
                "You can still continue, but this backend may fail until "
                "FFmpeg is installed.",
                parent=self)

        return opts

    def _show_pause_or_resume(self, paused: bool, enabled: bool = True) -> None:
        """Put the one of the pair that can act on screen, and take the
        other off.

        One owner: every route into a pause or out of one asks here, so the
        card can never show a Pause beside a Resume.
        """
        shown, hidden = ((self.resume_button, self.pause_button) if paused
                         else (self.pause_button, self.resume_button))
        if hidden.winfo_manager():
            hidden.pack_forget()
        if not shown.winfo_manager():
            if self.stop_button.winfo_manager():
                shown.pack(side="left", before=self.stop_button)
            else:
                shown.pack(side="left")
        self._set_button_enabled(shown, enabled)

    def _update_stop_button_visibility(self) -> None:
        """"Stop after this file" only where it can do anything.

        In a run that covers one file the graceful stop and the natural
        finish are the same event, so the button would be a no-op in the
        footer's widest slot.
        """
        show = self.run_total() > 1
        if show and not self.stop_button.winfo_manager():
            self.stop_button.pack(side="left", padx=(self._s(6), 0))
        elif not show and self.stop_button.winfo_manager():
            self.stop_button.pack_forget()

    def _show_run_controls(self) -> None:
        """Show Pause/Resume/Stop buttons and Cancel (separated)."""
        if not self._run_controls.winfo_manager():
            self._run_controls.pack(side="left")
        if not self.cancel_button.winfo_manager():
            self.cancel_button.pack(side="right")

    def _hide_run_controls(self) -> None:
        """Hide Pause/Resume/Stop/Cancel buttons when idle."""
        if self._run_controls.winfo_manager():
            self._run_controls.pack_forget()
        if self.cancel_button.winfo_manager():
            self.cancel_button.pack_forget()

    def set_controls_running(self, is_running: bool) -> None:
        if is_running:
            self._show_run_controls()
            self._update_stop_button_visibility()
            self._show_pause_or_resume(False)
            self._set_button_enabled(self.stop_button, True)
            self._set_button_enabled(self.cancel_button, True)
            self._set_button_enabled(self.start_button, False)
            if self.record_button:
                self._set_button_enabled(self.record_button, False)
            self.start_button.config(text="  Start transcription  ")
            self.readiness_var.set("")
            # One call owns every control that must freeze; _run_active() is
            # true from here even though the worker thread has not started yet.
            self._set_run_locked(True)
        else:
            self._hide_run_controls()
            self._stop_pause_blink()
            self._stop_liveness_ticker()
            self._sleep_inhibitor.release()
            # Nothing is running, so nothing carries the run's colour and no
            # row is being held.
            self._run_paused = False
            self._set_sash_colour(C.SASH_GRIP)
            self._set_run_locked(False)
            # Reads the flag just cleared, so the Start button comes back even
            # though this runs from the terminal-event handlers, where the
            # worker thread may still be tearing down.
            self._check_readiness()
            if self.record_button:
                self._set_button_enabled(self.record_button, True)
            # Let contextual banner set button text based on queue state.
            # worker_finished: this branch only runs from the done/failed/
            # fatal_error handlers, where the thread may still be tearing down.
            self._update_contextual_banner(worker_finished=True)

    def _requeue_cancelled(self, include_failed: bool = False) -> None:
        """Reset 'Cancelled' rows — and on a retry 'Failed' ones — to 'Queued'.

        Called only once the run is known to be starting. A row reset by a
        Start that then goes nowhere has lost the reason it failed, which is
        the one thing the user needed to read.
        """
        wanted = {CANCELLED, FAILED} if include_failed else {CANCELLED}
        statuses = self.file_status
        changed = False
        for path_str in list(self.file_paths):
            if statuses.get(path_str, QUEUED) in wanted:
                self.set_tree_row(path_str, status=QUEUED)
                self.file_errors.pop(path_str, None)
                changed = True
        if changed:
            self.refresh_file_tree()
            # The rows now say Queued, and the summary counts the same files.
            # Loading the model takes long enough that a summary left to the
            # run's first event would sit there contradicting them.
            self.update_overall_summary()

    def start_transcription(self, retry_failed: bool = False) -> None:
        opts = self.validate_before_run()
        if not opts:
            return

        # Fold any 'Cancelled' rows from a previous run back into the queue so
        # Start re-runs them — otherwise a cancelled file is stranded (re-runnable
        # only by Remove + re-Add) while the summary still counts it as queued.
        self._requeue_cancelled(include_failed=retry_failed)

        # Count only Queued files — don't re-process Done/Failed
        counts = self._count_by_status()
        queued_count = counts[QUEUED]
        if queued_count == 0:
            messagebox.showinfo("Nothing to transcribe",
                                "No queued files. Add files or retry failed ones.",
                                parent=self)
            return

        self._show_stats()  # reveal stats panel on first run
        # Only clear errors for files that are Queued (being re-run)
        statuses = self.file_status
        for path_str in list(self.file_errors.keys()):
            if statuses.get(path_str, QUEUED) == QUEUED:
                self.file_errors.pop(path_str, None)
        self._job_wall_start = time.time()
        self._batch_audio_done = 0.0
        # A run cancelled mid-file leaves this holding that file's figure,
        # which would inflate the next run's Details until its first event.
        self._batch_audio_done_current = 0.0
        self._batch_wall_start = time.time()
        self._file_paused_starts.clear()
        self._current_file_pct = 0.0
        self._current_file_idx = 0
        self._current_file_total = queued_count
        # Fixed here, not read live: a checkbox toggled mid-run must not
        # redraw the pass already under way.
        self._run_diarize = bool(opts.diarize)
        self._current_phase_code = ""
        self._ack_pending = None
        self._eta_phase_group = None
        self._eta_smoother.reset()
        self._hour_takes_smoother.reset(warmup=self._HOUR_TAKES_WARMUP)
        self._hour_all_smoother.reset(warmup=self._HOUR_TAKES_WARMUP)
        # Before the card is first drawn below: a rerun must not open on
        # the previous run's estimate.
        self._last_file_eta = None
        self._last_file_eta_s = None
        self._transcribe_wall_done = 0.0
        self._transcribe_wall_current = 0.0
        self._diarize_wall_done = 0.0
        self._diarize_wall_current = 0.0
        self._hide_result_card()
        self._show_run_card()
        # No figure at all: nothing is being measured while the model
        # loads — "0%" under a Loading banner reads as a stall, and a
        # dash at the headline's weight reads as a broken bar. The label
        # keeps its line, so the card does not jump when the figure lands.
        self._run_pct_var.set("")
        # A rerun after a finished run would otherwise open on the
        # previous run's full bar.
        self._cancel_progress_anim(self.current_progress)
        self.current_progress["value"] = 0
        self._show_run_paused(False)
        self.set_controls_running(True)
        # Everything from here to worker_thread.start() runs with the
        # controls already locked. An exception in it is caught by the
        # global handler, which keeps the app alive — so without this the
        # lock would latch on with no worker to release it and every
        # locked control would stay dead until restart.
        try:
            self._apply_app_state("running", idx=0, total=queued_count, filename="loading model…")
            # Indeterminate progress during model loading; the stage
            # label under the bar names what the motion is about.
            self.current_progress.config(mode="indeterminate")
            self.current_progress.start(20)
            self._run_stage_var.set(presenter.running_banner_word(""))
            self.job_status_var.set("Starting…")
            self.current_file_var.set("Preparing…")
            self.current_phase_var.set("Loading model")
            self._current_lang = ""
            self._last_file_speed = None
            self._last_file_eta = None
            self._last_file_eta_s = None
            self._last_file_elapsed_s = 0.0
            self._last_job_wall = 0.0
            self._last_finished_file_path = None
            self._segments_done = 0
            self._words_transcribed = 0
            self._current_file_path = None
            self._reset_preview()
            # Something to read while the model loads: the pane would
            # otherwise sit as a bare rectangle for the whole of it.
            self._set_preview_placeholder("Loading the model…")
            # An open Details panel would otherwise hold the previous
            # run's sentences until this run's first progress event.
            self._refresh_run_details()
            self._run_files_done = 0
            self._run_files_failed = 0
            self._run_files_total = queued_count
            # Log run info for multi-run sessions
            run_num = self._session_run_count + 1
            lang = self.language_var.get()
            model_label = self.model_var.get()
            if run_num > 1:
                # Prose with the display name, not developer key=value pairs and a
                # raw ISO code the language dropdown never showed the user.
                lang_name = LANGUAGE_DISPLAY.get(lang, lang)
                self.log(f"Run {run_num} — {plural(queued_count, 'file')}, "
                         f"{lang_name}, {model_label}")
            # Taskbar: indeterminate during model load
            self._taskbar.set_state(TaskbarProgress.TBPF_INDETERMINATE)
            self.save_config_from_ui()
            # Prevent sleep if user opted in
            if self.prevent_sleep_var.get():
                if not self._sleep_inhibitor.acquire():
                    self.log("Warning: could not prevent system sleep. Your computer may sleep during long batches.")
            self._detect_device_info()

            # The session resets the flags, the pause clock and the run
            # counters, then starts the guarded worker thread.
            self._session.start(opts)

            # Both readings refresh only while that thread is alive, so
            # they are started once it exists.
            self._start_elapsed_ticker()
            self._start_liveness_ticker()
            self._refresh_vram()
        except Exception:
            # No worker was started, so nothing will post done/failed and
            # nothing else would ever call set_controls_running(False).
            logger.error("Run setup failed after locking the UI", exc_info=True)
            self.set_controls_running(False)
            raise

    def pause_processing(self) -> None:
        if not (self.worker_thread and self.worker_thread.is_alive()):
            return
        self._session.pause()
        self._show_pause_or_resume(True)
        # The engine pauses at its next safe point, which in a long pass is
        # seconds away. Until it reports, the card says what is actually
        # happening — the request is in flight — and holds that line
        # against the progress events still landing.
        self._ack_pending = "pausing"
        self._run_time_left_var.set("Pausing — finishing the current step…")
        self.job_status_var.set("Pause requested. Will pause at the next safe point.")
        self.log("Pause requested.")
        self._start_pause_blink()

    def resume_processing(self) -> None:
        if not (self.worker_thread and self.worker_thread.is_alive()):
            return
        self._session.resume()
        self._show_pause_or_resume(False)
        self._ack_pending = None
        self._run_time_left_var.set("Resuming…")
        self.job_status_var.set("Resuming…")
        self._stop_pause_blink()
        self.log("Resume requested.")

    # Seconds without any motion on the card before the figure starts
    # breathing, and how long a stall runs before the card says so in
    # words rather than a pulse.
    _STALL_AFTER_S = 5.0
    _STALL_ESCALATE_S = 20.0
    # The breath's far end, as a blend toward the card. Shallow enough
    # that the trough never reads as a disabled control in a still frame.
    _STALL_MIX = 0.25

    def _liveness_fg(self) -> str:
        """The figure's resting colour for the run's current state."""
        return (self.CLR_PAUSED_FG if self._run_paused
                else self.CLR_RUNNING_FG)

    def _soft_fg(self, hex_color: str, mix: float) -> str:
        """*hex_color* blended toward the card, for the breath's far end."""
        r, g, b = self._hex_to_rgb(hex_color)
        br, bg_, bb = self._hex_to_rgb(C.BG_CARD)
        return "#%02x%02x%02x" % (int(r + (br - r) * mix),
                                  int(g + (bg_ - g) * mix),
                                  int(b + (bb - b) * mix))

    def _start_liveness_ticker(self) -> None:
        self._stop_liveness_ticker()
        self._last_progress_mono = time.monotonic()
        self._liveness_tick()

    def _liveness_tick(self) -> None:
        if not (self.worker_thread and self.worker_thread.is_alive()):
            self._liveness_id = None
            return
        gap = time.monotonic() - self._last_progress_mono
        stalled = (not self._run_paused and not self._ack_pending
                   and gap > self._STALL_AFTER_S)
        if stalled:
            self._stall_cycles += 1
            self._liveness_soft = not self._liveness_soft
            # The first breath is the soft onset; from the second the
            # trough holds its full depth. A fade that restarted on every
            # engine report never reached visible intensity between the
            # reports of a healthy but slow pass.
            mix = (self._STALL_MIX if self._stall_cycles >= 2
                   else self._STALL_MIX * 0.5)
            colour = (self._soft_fg(self._liveness_fg(), mix)
                      if self._liveness_soft else self._liveness_fg())
            # Past a real stretch the pulse is not enough: the card says
            # what is happening, and the next progress event's render
            # takes the line back.
            if (gap > self._STALL_ESCALATE_S
                    and not self._stall_escalated):
                self._stall_escalated = True
                self._run_time_left_var.set(
                    "Still working — a long stretch of audio…")
        else:
            self._stall_cycles = 0
            self._stall_escalated = False
            self._liveness_soft = False
            colour = self._liveness_fg()
        try:
            self._run_pct_label.configure(foreground=colour)
        except tk.TclError:
            pass
        self._liveness_id = self.after(700, self._liveness_tick)

    def _stop_liveness_ticker(self) -> None:
        if self._liveness_id:
            self.after_cancel(self._liveness_id)
            self._liveness_id = None
        self._liveness_soft = False
        self._stall_cycles = 0
        self._stall_escalated = False

    def _start_pause_blink(self) -> None:
        """Begin blinking '[Paused]' in the title bar for visual pause feedback."""
        if getattr(self, "_pause_blink_id", None) is not None:
            return  # already blinking: one chain, and one title to return to
        # What the window is called between frames, so a blink that stops
        # on a blank one puts the run's own title back.
        self._title_before_pause = self.title()
        self._pause_blink_visible = True
        self._pause_blink_id: Optional[str] = None
        self._do_pause_blink()

    def _do_pause_blink(self) -> None:
        """Toggle title between '[Paused]' and plain to create a blink effect."""
        if self.pause_event.is_set():
            return  # no longer paused
        if self._pause_blink_visible:
            self.title(f"[PAUSED] \u2014 {APP_TITLE}")
        else:
            self.title(f"         \u2014 {APP_TITLE}")
        self._pause_blink_visible = not self._pause_blink_visible
        self._pause_blink_id = self.after(800, self._do_pause_blink)

    def _stop_pause_blink(self) -> None:
        """Stop the pause blink and put the run's own title back.

        The blink alternates the title with a run of spaces, so stopping
        on that frame would leave the window unnamed until something else
        renamed it — and a resumed run is renamed by its next progress
        report, which one of the engines never sends.
        """
        if getattr(self, "_pause_blink_id", None):
            self.after_cancel(self._pause_blink_id)
            self._pause_blink_id = None
            if getattr(self, "_title_before_pause", ""):
                self.title(self._title_before_pause)

    # --- Elapsed ticker (1-second independent refresh) ---

    def _start_elapsed_ticker(self) -> None:
        """Begin updating elapsed/speed every second, independent of worker events."""
        self._stop_elapsed_ticker()
        self._tick_elapsed()

    def _tick_elapsed(self) -> None:
        """Update elapsed time and speed from wall-clock. Reschedules every 1 second."""
        if not (self.worker_thread and self.worker_thread.is_alive()):
            return
        # Per-file elapsed
        if self._current_file_path and self._current_file_path in self._file_wall_starts:
            file_wall = self._file_elapsed(self._current_file_path)
            self._last_file_elapsed_s = file_wall
            # Compute speed from file duration and progress percent
            dur = self.file_durations.get(self._current_file_path)
            pct = getattr(self, "_current_file_pct", 0.0)
            if dur and dur > 0 and pct > 0 and file_wall > 0:
                processed = dur * (pct / 100.0)
                self._last_file_speed = processed / file_wall
        # Job-level elapsed
        elif self._job_wall_start > 0:
            self._last_file_elapsed_s = self._elapsed(self._job_wall_start)
        # The Details clock follows this ticker rather than the engine's
        # reports, so "Running for" holds its pace through a cancel's
        # teardown and the quiet stretches of a long pass.
        self._refresh_run_details()
        self._elapsed_ticker_id = self.after(1000, self._tick_elapsed)

    def _stop_elapsed_ticker(self) -> None:
        """Stop the 1-second elapsed ticker."""
        if self._elapsed_ticker_id:
            self.after_cancel(self._elapsed_ticker_id)
            self._elapsed_ticker_id = None

    # --- GPU / device info ---

    def _start_device_detection(self) -> None:
        """Read the device once the import it needs has been paid for.

        Naming the device means importing torch, seconds of it the first
        time, and the window would hold still for all of them. The thread
        does nothing but that import and then says so on the event queue;
        the answer itself is composed where every other one is, on the main
        thread, by which point the import is no longer the expensive part.
        """
        def _warm() -> None:
            try:
                import torch  # noqa: F401 — imported here so the read is cheap
            except Exception:
                # Absent or broken: _detect_device_info reports CPU mode.
                logger.debug("torch unavailable for device detection", exc_info=True)
            self.post_event("device_probe_ready")

        threading.Thread(target=_warm, name="device-probe", daemon=True).start()

    def _detect_device_info(self) -> None:
        """Detect GPU/device and set device_info_var. Safe to call on any platform."""
        try:
            import torch
            if torch.cuda.is_available():
                idx = torch.cuda.current_device()
                name = torch.cuda.get_device_name(idx)
                total = torch.cuda.get_device_properties(idx).total_memory / (1024 ** 3)
                free = (total - torch.cuda.memory_allocated(idx) / (1024 ** 3))
                self.device_info_var.set(f"GPU: {name}  ({free:.1f}/{total:.1f} GB free)")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                # Apple Silicon — CTranslate2 uses CPU, but we show the chip info
                import platform
                chip = platform.processor() or "Apple Silicon"
                self.device_info_var.set(f"{chip} (CPU mode — MPS not supported by CTranslate2)")
            else:
                self.device_info_var.set("CPU mode")
        except ImportError:
            self.device_info_var.set("CPU mode")
        except Exception:
            logger.debug("Device detection failed", exc_info=True)
            self.device_info_var.set("")

    def _refresh_vram(self) -> None:
        """Update VRAM usage during transcription. Reschedules every 5 seconds."""
        if not (self.worker_thread and self.worker_thread.is_alive()):
            return
        try:
            import torch
            if torch.cuda.is_available():
                idx = torch.cuda.current_device()
                name = torch.cuda.get_device_name(idx)
                total = torch.cuda.get_device_properties(idx).total_memory / (1024 ** 3)
                allocated = torch.cuda.memory_allocated(idx) / (1024 ** 3)
                self.device_info_var.set(
                    f"GPU: {name}  ({allocated:.1f}/{total:.1f} GB used)")
        except Exception:
            pass  # keep whatever was last shown
        self._vram_ticker_id = self.after(5000, self._refresh_vram)

    def _stop_vram_ticker(self) -> None:
        """Stop periodic VRAM refresh."""
        if self._vram_ticker_id:
            self.after_cancel(self._vram_ticker_id)
            self._vram_ticker_id = None

    def request_stop_after_current(self) -> None:
        if not (self.worker_thread and self.worker_thread.is_alive()):
            return
        # The session releases the pause as well: a paused worker is parked
        # in wait_if_paused and would never reach the stop check.
        self._session.stop_after_current()
        self._stop_pause_blink()
        # Neither can act now: the run is ending after the file in hand.
        self._show_pause_or_resume(False, enabled=False)
        self.job_status_var.set("Will stop after the current file.")
        self.log("Stop requested. The app will stop after the current file finishes.")

    def request_cancel_now(self) -> None:
        if not (self.worker_thread and self.worker_thread.is_alive()):
            return
        self._session.cancel()
        self._stop_pause_blink()
        self._ack_pending = "cancelling"
        self._run_time_left_var.set("Cancelling…")
        # The title is a surface too; left alone it goes on quoting the
        # file's progress while everything beneath it says Cancelling.
        self.title(f"[Cancelling\u2026] \u2014 {APP_TITLE}")
        # Every surface states the request: a banner and a row still
        # reading "Identifying speakers" beside a card saying
        # "Cancelling…" is the window disagreeing with itself.
        self._update_banner("stopped", presenter.banner_word("cancelling"))
        if self._current_file_path:
            self.set_tree_row(self._current_file_path)
        # None of these can act on a run being cancelled; a control left
        # live invites a click the engine will ignore.
        self._show_pause_or_resume(self._run_paused, enabled=False)
        self._set_button_enabled(self.stop_button, False)
        self._set_button_enabled(self.cancel_button, False)
        self.job_status_var.set("Cancel requested. Stopping at the next safe point.")
        self.log("Immediate cancel requested.")

    def post_event(self, kind: str, **payload) -> None:
        self.event_queue.put((kind, payload))

    # ------------------------------------------------------------------
    # Live recording
    # ------------------------------------------------------------------

    def _update_recording_visibility(self) -> None:
        """Show or hide the Record button and recording panel based on the experimental toggle."""
        enabled = self._experimental_recording_var.get()
        if not enabled and not self._confirm_dictation_off():
            # Keeping the feature on is what keeps the text reachable.
            self._experimental_recording_var.set(True)
            return
        if enabled:
            # Show Record button (if deps available and not already packed)
            if self.record_button and not self.record_button.winfo_manager():
                self.record_button.pack(side="left",
                                        padx=(PAD_TOOLBAR_GAP, 0))
        else:
            # Stop any active recording
            if self._recording_active():
                self._stop_recording()
            # Hide the dictation pane if visible, restore the plan card
            self._hide_recording_panel()
            # Hide Record button
            if self.record_button and self.record_button.winfo_manager():
                self.record_button.pack_forget()
        self.save_config_from_ui()

    def _confirm_dictation_off(self) -> bool:
        """Ask before turning live recording off over unsaved dictated text.

        The pane is the only place that text lives, and turning the feature
        off takes the pane with it — the loss the quit prompt names, in the
        same words, asked at the moment it becomes certain. Agreeing
        empties the pane, so the
        window keeps no text a switched-off feature would have to come back
        on screen to show.
        """
        if not self._unsaved_dictation():
            return True
        if not messagebox.askyesno(
            "Turn off live recording?",
            "The dictated text has not been saved and will be lost. "
            "Turn live recording off anyway?",
            parent=self._adv_dialog,
        ):
            return False
        self._rec_text.delete("1.0", "end")
        self._rec_saved_text = ""
        return True

    def _toggle_recording(self) -> None:
        """Start or stop live recording."""
        if self._recording_active():
            self._stop_recording()
        else:
            self._start_recording()

    def _start_recording(self) -> None:
        """Begin live speech-to-text recording."""
        # Block if batch transcription is running
        if self.worker_thread and self.worker_thread.is_alive():
            self._notify_run_busy("dictation can't start.")
            return
        # The check holds an engine on the same device with the same
        # precision, and dictation has to keep pace with the microphone.
        if self._selftest_active():
            self._notify_selftest_busy("dictation can't start.")
            return

        from hebrewscribe.core.recorder import LiveRecorder

        # Resolve model spec from current language selection
        model_spec = self.get_selected_model_spec()
        if not model_spec:
            messagebox.showerror(
                "No model selected",
                "Dictation needs a transcription model. Choose a language, and "
                "HebrewScribe will pick the model for it.",
                parent=self)
            return

        # Dictation transcribes with faster-whisper whatever the engine
        # setting says, so the model list's own name for the model is resolved
        # to the repository faster-whisper fetches. That repository is what the
        # question is asked about, and what the recorder is given: a download
        # reports its progress only when it is named as a repository.
        model_spec = faster_whisper_repo(model_spec)

        # Dictation needs the same model a batch does, so it asks the same
        # question before fetching gigabytes. Asked before anything on screen
        # moves: declining has to leave the window exactly as it was.
        if not self._confirm_first_download(model_spec):
            return

        language = self.language_var.get().strip()
        device = self.device_var.get().strip()
        compute_type = self.compute_type_var.get().strip()

        self._show_recording_panel()
        self._widen_for_recording()

        # Update button appearance
        if self.record_button:
            self.record_button.configure(
                text="  Stop recording  ",
                background=self._BTN_STYLES["destructive"]["bg"],
                foreground=self._BTN_STYLES["destructive"]["fg"],
                activebackground=self._BTN_STYLES["destructive"]["press_bg"],
            )
            self.record_button._btn_colors = self._BTN_STYLES["destructive"]

        self._set_recording_locked(True)

        # Update right panel heading
        self._run_subtitle.configure(text="Live speech-to-text")

        self._rec_status_var.set("Starting…")

        # Create and start recorder. The controls are already frozen, and the
        # freeze is a stored flag rather than something derived from the
        # recorder — so a failure here has to release it, or the Start button
        # and "Identify speakers" stay dead for the rest of the session.
        try:
            self._recorder = LiveRecorder(
                event_callback=self.post_event,
                language=language,
                model_spec=model_spec,
                device=device,
                compute_type=compute_type,
            )
            self._recorder.start()
        except Exception:
            self._recorder = None
            # Nothing of dictation reached the microphone, so nothing of it
            # stays on screen. Without this the window keeps a red "Stop
            # recording" over an empty pane, and only a recorder that was
            # never built could put it back.
            self._hide_recording_panel()
            self._reset_record_button()
            self._rec_status_var.set("")
            self._set_recording_locked(False)
            raise

    def _show_recording_panel(self) -> None:
        """Bring the dictation pane to the front of the right-hand panel."""
        self._hide_plan_card()
        if self._run_details_frame.winfo_manager():
            self._run_details_frame.pack_forget()
        if not self._recording_panel.winfo_manager():
            self._recording_panel.pack(fill="both", expand=True)

    def _hide_recording_panel(self) -> None:
        """Take the dictation pane away and give the panel back.

        The inverse of showing it, in one place: the pane goes, the width
        it was given goes with it, and the plan is what the panel shows
        again unless a run's own totals are open there.
        """
        if not self._recording_panel.winfo_manager():
            return
        self._recording_panel.pack_forget()
        self._restore_pre_recording_sash()
        if not self._run_details_frame.winfo_manager():
            self._show_plan_card()

    def _reset_record_button(self) -> None:
        """Put Record back to the word and the colours it idles in."""
        if not self.record_button:
            return
        colors = self._BTN_STYLES["secondary"]
        self.record_button.configure(
            text="  Record  ",
            background=colors["bg"],
            foreground=colors["fg"],
            activebackground=colors["press_bg"],
        )
        self.record_button._btn_colors = colors

    def _set_recording_locked(self, locked: bool) -> None:
        """Freeze/unfreeze every control that must not be used while dictating.

        The one owner of that question, so a control added later has somewhere
        to join instead of deciding for itself.

        Speaker identification is cleared as well as held: dictation
        transcribes the microphone directly and carries no speaker pass, so a
        plan that claims otherwise promises something the feature cannot do.
        The user's own setting is put back when dictation ends, and
        save_config_from_ui persists the held value, so quitting mid-dictation
        keeps the preference.

        The flag is raised before the choice is cleared: that write fires the
        readiness trace, and _check_readiness would otherwise re-enable the
        Start button this call had just frozen.
        """
        self._recording_locked = locked
        if locked:
            self._set_button_enabled(self.start_button, False)
            if self._diarize_before_recording is None:
                self._diarize_before_recording = self.diarize_var.get()
            self.diarize_var.set(False)
        elif self._diarize_before_recording is not None:
            self.diarize_var.set(self._diarize_before_recording)
            self._diarize_before_recording = None
        if not locked:
            # Readiness has the only say on Start once dictation releases it:
            # it may still be legitimately disabled, e.g. with an empty queue.
            self._check_readiness()

    def _stop_recording(self) -> None:
        """Stop live recording without blocking the GUI.

        recorder.stop() joins worker threads — up to ~10 s when a segment is
        mid-transcription — so it runs off the Tk main thread. The button
        reset and status happen in the rec_stopped handler; until then the
        Record button stays disabled so a re-start can't race the old
        threads.
        """
        recorder, self._recorder = self._recorder, None
        if recorder is None:
            return
        self._rec_status_var.set("Stopping…")
        if self.record_button:
            self._set_button_enabled(self.record_button, False)
        threading.Thread(target=recorder.stop, daemon=True,
                         name="rec-stop").start()

    def _copy_rec_text(self) -> None:
        """Copy recorded text to clipboard (minus display-only RLM marks)."""
        text = self._rec_text.get("1.0", "end-1c").replace(chr(0x200F), "").strip()
        if text:
            self.clipboard_clear()
            self.clipboard_append(text)

    def _clear_rec_text(self) -> None:
        """Clear the recorded text area (confirmed — dictation has no undo)."""
        if self._rec_text.get("1.0", "end-1c").strip():
            if not messagebox.askyesno(
                "Clear text?",
                "Clear the dictated text? This cannot be undone.",
                parent=self,
            ):
                return
        self._rec_text.delete("1.0", "end")
        self._rec_saved_text = ""

    def _save_rec_text(self) -> None:
        """Save recorded text to a file (minus display-only RLM marks)."""
        text = self._rec_text.get("1.0", "end-1c").replace(chr(0x200F), "").strip()
        if not text:
            return
        from tkinter import filedialog
        path = filedialog.asksaveasfilename(
            parent=self,
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
            title="Save recording text",
            # A name and a folder to start from, so the dialog opens ready
            # to accept. The date carries no time: a colon cannot appear in
            # a Windows file name, and the dialog drops a name that has one.
            initialfile=f"transcript-{time.strftime('%Y-%m-%d')}.txt",
            # Read from the chip that owns the output folder, never written
            # back to it — a run reads that value, and it keeps one owner.
            initialdir=self.output_dir_var.get().strip() or str(Path.home()),
        )
        if path:
            try:
                # The same all-or-nothing write the transcripts get: an
                # existing file chosen here keeps its contents unless the
                # replacement is written in full.
                write_atomic(Path(path), text)
            except OSError as e:
                messagebox.showerror("Save failed", str(e), parent=self)
                return
            # What the quit prompt compares against. Stored as the pane
            # renders it, marks and all, because that is what it reads back.
            self._rec_saved_text = self._rec_text.get("1.0", "end-1c").strip()

    def _release_claim(self, path_str: Optional[str]) -> None:
        """Forget a claim once the row itself carries the outcome."""
        self._queue.release_claim(path_str)

    def _ensure_determinate_progress(self) -> None:
        """Switch the card's bar back to determinate if it's pulsing."""
        bar = self.current_progress
        if str(bar.cget("mode")) == "indeterminate":
            self._cancel_progress_anim(bar)
            bar.stop()
            bar.config(mode="determinate", maximum=100, value=0)

    def _cancel_progress_anim(self, bar: ttk.Progressbar) -> None:
        """Cancel every pending animation frame scheduled for this bar."""
        anim_key = f"_anim_{id(bar)}"
        for aid in getattr(self, anim_key, ()):
            try:
                self.after_cancel(aid)
            except Exception:
                pass
        setattr(self, anim_key, [])

    def _smooth_set_progress(self, bar: ttk.Progressbar, target: float,
                             steps: int = 6, interval: int = 30) -> None:
        """Animate a progress bar from its current value to target over steps frames."""
        # Cancel ALL pending frames of the previous animation — keeping only
        # the last after-id let stale frames land after a newer value and
        # drag the bar backward.
        self._cancel_progress_anim(bar)
        try:
            current = float(bar["value"])
        except (tk.TclError, ValueError):
            current = 0.0
        if abs(target - current) < 0.5:
            bar["value"] = target
            return
        anim_key = f"_anim_{id(bar)}"
        delta = target - current
        ids = []
        for i in range(1, steps + 1):
            val = current + delta * (i / steps)
            ids.append(self.after(i * interval, lambda v=val: bar.configure(value=v)))
        setattr(self, anim_key, ids)

    def _build_completion_stats(self, wall_seconds: float, done: int, failed: int) -> str:
        """Build a one-line stats summary after batch completion.

        When multiple runs have occurred in the session, appends cumulative
        session totals after the current run's stats.
        """
        parts = []
        audio_total = self._batch_audio_done
        if audio_total > 0:
            parts.append(f"Audio: {format_hms(audio_total)}")
        if wall_seconds > 0:
            parts.append(f"Real time: {format_hms(wall_seconds)}")
        if audio_total > 0 and wall_seconds > 0:
            speed = audio_total / wall_seconds
            parts.append(f"Speed: {speed:.1f}x")
        run_stats = "  |  ".join(parts)

        # Append cumulative session stats when there have been multiple runs
        if self._session_run_count > 1:
            s_parts = []
            s_audio = self._session_audio_total
            s_wall = self._session_wall_total
            if s_audio > 0:
                s_parts.append(f"Audio: {format_hms(s_audio)}")
            if s_wall > 0:
                s_parts.append(f"Real time: {format_hms(s_wall)}")
            if s_audio > 0 and s_wall > 0:
                s_speed = s_audio / s_wall
                s_parts.append(f"Speed: {s_speed:.1f}x")
            if s_parts:
                session_stats = "  |  ".join(s_parts)
                return f"{run_stats}  \u00b7  Session: {session_stats}"

        return run_stats

    def process_event_queue(self) -> None:
        try:
            while True:
                kind, payload = self.event_queue.get_nowait()
                try:
                    self._handle_event(kind, payload)
                except Exception:
                    logger.error("Error handling event %s", kind, exc_info=True)
        except queue.Empty:
            pass
        self._event_poll_id = self.after(120, self.process_event_queue)

    # The GUI's own event kinds — put on the queue by app.py itself (folder
    # scans, duration probes, the device probe), never posted by the engine.
    # Everything else the dispatcher accepts is registered in
    # hebrewscribe.core.events.
    _UI_EVENT_KINDS = frozenset({
        "file_duration", "folder_scan_done", "device_probe_ready",
    })

    def _handle_event(self, kind: str, payload: dict) -> None:
        """Process a single worker event. Exceptions are caught by the caller."""
        if kind == "log":
            # phase auto-classified by _classify_log_phase; workers may pass
            # an explicit level (e.g. diarization warnings)
            self.log(payload["message"], level=payload.get("level", "info"))
        elif kind == "file_duration":
            path_str = payload["path"]
            dur = payload["duration"]
            if dur is None:
                self.file_unreadable.add(path_str)
            else:
                self.file_durations[path_str] = dur
                self.file_unreadable.discard(path_str)
            self.set_tree_row(path_str)
            self._update_batch_duration_summary()
        elif kind == "device_probe_ready":
            self._detect_device_info()
        elif kind == "folder_scan_done":
            self._update_add_button_state()
            found = payload.get("files") or []
            if found:
                self._append_files(sorted(found))
            else:
                # Before the first run the log pane isn't visible yet, so a
                # log-only notice would be invisible. Deferred rather than
                # opened here, because a modal inside an event handler stops
                # the queue being drained.
                self._notify_no_files(
                    "No supported audio/video files were found in:\n"
                    f"{payload.get('root', '')}")
        elif kind == "job_status":
            # The run's own count comes from the queue, the same place the
            # run card reads it, so the two can never disagree.
            self.job_status_var.set(presenter.job_status_line(
                payload["code"], idx=self._queue.run_index(),
                total=self.run_total(), name=payload.get("name"),
                retry=payload.get("retry", False)))
        elif kind == "download_start":
            repo = payload.get("repo_id", "")
            self.job_status_var.set(f"Downloading model: {repo}")
            self.current_phase_var.set("Downloading model\u2026")
            self.current_file_var.set(repo)
            self._show_stats()
            self.current_progress.config(mode="indeterminate")
            self.current_progress.start(20)
            self._run_stage_var.set("Downloading model")
            self._update_banner("running",
                                presenter.download_banner(None, None, None))
        elif kind == "download_progress":
            downloaded = payload.get("downloaded", 0)
            total = payload.get("total", 0)
            desc = payload.get("file_desc", "")
            pct = download_percent(downloaded, total)
            if pct is not None:
                self._ensure_determinate_progress()
                self._smooth_set_progress(self.current_progress, pct)
                mb_done = downloaded / (1024 * 1024)
                mb_total = total / (1024 * 1024)
                phase_desc = desc if desc.lower().startswith("download") else f"Downloading {desc}"
                self.current_phase_var.set(
                    f"{phase_desc}  ({mb_done:.0f} / {mb_total:.0f} MB)")
                # The banner is where the download is stated: it is on screen
                # for the whole of it, and a first-use download runs to
                # gigabytes, so how far it has got has to be readable. It is
                # the one banner that carries a figure.
                self._update_banner("running", presenter.download_banner(
                    pct, mb_done, mb_total))
        elif kind == "download_done":
            self._ensure_determinate_progress()
            self._cancel_progress_anim(self.current_progress)
            self.current_progress["value"] = 100
            self.current_phase_var.set("Download complete. Loading model\u2026")
            self.job_status_var.set("Loading model\u2026")
            word = presenter.running_banner_word(self._surface_phase())
            self._update_banner("running", word)
            self._run_stage_var.set(word)
        elif kind == "current_file":
            self.current_file_var.set(bidi_name(payload.get("name", "--")))
            phase = payload.get("phase", "")
            phase_text = presenter.phase_label(phase) if phase else "--"
            self.current_phase_var.set(phase_text)
            self._note_phase(phase)
            if payload.get("language"):
                self._current_lang = payload["language"]
            if phase == "identifying_speakers":
                # This phase precedes transcription, so nothing has reached the
                # preview yet. Say what is happening rather than show a blank.
                self._set_preview_placeholder("Identifying the speakers…")
            # A blocking phase (openai-whisper) pulses the bar
            if phase == "transcribing_openai":
                if str(self.current_progress.cget("mode")) != "indeterminate":
                    self.current_progress.config(mode="indeterminate")
                    self.current_progress.start(20)
        elif kind == "current_progress":
            if not self._run_active():
                # A last figure can arrive behind the event that ended the
                # run. Acting on it puts the running title and the running
                # bar back over a finished one, so the window contradicts
                # itself; the run is over and this figure is about nothing.
                return
            self._ensure_determinate_progress()
            self._last_progress_mono = time.monotonic()
            self.current_phase_var.set(
                presenter.phase_label(payload["phase"])
                if payload.get("phase") else self.current_phase_var.get())
            self._note_phase(payload.get("phase") or "")
            # The speaker pass names its own stage in the pane, which has
            # nothing else to show for the length of the pass.
            step = payload.get("step")
            if step and not self._preview_has_content:
                note = self._SPEAKER_STEP_NOTES.get(step)
                if note and note != self._last_step_note:
                    self._last_step_note = note
                    self._set_preview_placeholder(note)
            # Store typed values for breathing line compose
            speed = payload.get("speed")
            self._last_file_speed = float(speed) if isinstance(speed, (int, float)) and speed > 0 else None
            # The engine's estimate goes through the smoother; the card
            # renders only what the smoother is willing to show.
            self._last_file_eta_s = self._eta_smoother.update(
                time.monotonic(), payload.get("eta"))
            self._last_file_eta = (format_hms(self._last_file_eta_s)
                                   if self._last_file_eta_s is not None
                                   else None)
            elapsed_val = payload.get("elapsed")
            if isinstance(elapsed_val, (int, float)):
                self._last_file_elapsed_s = float(elapsed_val)
                # Each pass reports its own working time; kept apart so no
                # figure prices one pass with the other's clock.
                phase_now = payload.get("phase") or ""
                if phase_now in presenter.SPEAKER_PHASES:
                    self._diarize_wall_current = float(elapsed_val)
                elif phase_now.startswith("transcribing"):
                    self._transcribe_wall_current = float(elapsed_val)
            processed = payload.get("processed_seconds")
            total_sec = payload.get("total_seconds")
            self._render_run_progress(payload)
            self._refresh_run_details()
            # The whole file's figure, the same one the card leads with —
            # the raw per-pass percentage would send the title and the
            # taskbar backwards as one pass hands over to the next.
            self._apply_app_state("running",
                                  idx=self._current_file_idx,
                                  total=self._current_file_total,
                                  filename=self.current_file_var.get(),
                                  file_pct=self._current_file_pct)
            if processed is not None and total_sec is not None and total_sec > 0:
                self._batch_audio_done_current = float(processed)
        elif kind == "overall_progress":
            # No args: rescan the tree. The worker's payload counts are
            # per-run, so on a Continue or retry they would mix with the
            # whole-session totals shown everywhere else.
            self.update_overall_summary()
        elif kind == "file_started":
            self._ensure_determinate_progress()
            path_str = payload["path"]
            self._current_file_path = path_str
            # This attempt writes the file's transcript from the start, so
            # whatever an earlier one left behind goes with it — the row
            # would otherwise open one attempt after the other, and copy
            # both. Cleared here, where an attempt is known to have begun:
            # every other file keeps the text it produced.
            self.file_previews.pop(path_str, None)
            self.file_speakers.pop(path_str, None)
            self._file_wall_starts[path_str] = time.time()
            self._file_paused_starts[path_str] = self._paused_now()
            self.set_tree_row(path_str, status=RUNNING)
            # The row now says Running, so file_status alone keeps this file
            # from being handed out again and the claim has done its job.
            self._release_claim(path_str)
            # Same RTL base the window title and the queue rows already give
            # this name; without it the card beside them scrambles.
            self.current_file_var.set(bidi_name(payload["name"]))
            self.current_phase_var.set(presenter.phase_label(
                payload["phase"], idx=payload.get("idx"),
                total=payload.get("total")) if payload.get("phase")
                else "Starting")
            self._cancel_progress_anim(self.current_progress)
            self.current_progress["value"] = 0
            self._current_file_pct = 0.0
            self._last_pass_pct = 0.0
            # A file in hand is being measured, so the figure is a real
            # zero rather than the load state's blank.
            self._run_pct_var.set("0%")
            self._note_phase(payload.get("phase") or "")
            self._diarize_wall_current = 0.0
            self._transcribe_wall_current = 0.0
            self._update_stop_button_visibility()
            # Which file this is, and how many the run covers, are the
            # queue's answers rather than the event's: it can gain and lose
            # files while the run is going, and a figure fixed when the file
            # began would go on quoting the queue as it was.
            self._current_file_idx = self._queue.run_index()
            self._current_file_total = self.run_total()
            self._refresh_run_subtitle()
            self._batch_audio_done_current = 0.0
            # Reset per-file state for breathing line
            self._last_file_speed = None
            self._last_file_eta = None
            self._last_file_eta_s = None
            self._last_file_elapsed_s = 0.0
            self._segments_done = 0
            self._words_transcribed = 0
            self._reset_preview()
            self._show_transcript_header(path_str)
            self._apply_app_state("running",
                                  idx=self._current_file_idx,
                                  total=self._current_file_total,
                                  filename=payload.get("name", ""))
        elif kind == "preview":
            self._last_progress_mono = time.monotonic()
            text = payload.get("text", "").strip()
            if text:
                self._append_preview(
                    text,
                    speaker_label=payload.get("speaker_label"),
                    new_turn=payload.get("new_turn", True))
                # Update segment & word counters (shown in tooltip). A segment
                # spanning a speaker change arrives as several events; only the
                # first carries segment_advance, so the count stays per segment.
                if payload.get("segment_advance", True):
                    self._segments_done += 1
                self._words_transcribed += len(text.split())
        elif kind == "speakers_detected":
            # Speaker identification runs before transcription, so the preview
            # pane would otherwise sit empty until the first segment arrives.
            count = payload.get("count", 0)
            if count:
                self._set_preview_placeholder(
                    f"{plural(count, 'speaker')} detected — transcribing…")
        elif kind == "file_finished":
            path_str = payload["path"]
            self._last_finished_file_path = path_str
            self._run_files_done += 1
            # The transcripts this file produced, so its row can show them.
            self.file_outputs[path_str] = list(payload.get("outputs") or [])
            self.set_tree_row(path_str, status=DONE)
            # Eased, not snapped: the bar is allowed to be seen finishing.
            self._smooth_set_progress(self.current_progress, 100)
            self._current_file_pct = 100.0
            language = payload.get("language")
            if language:
                self._current_lang = language
            # The file's whole transcript belongs on screen as the file
            # ends — typed out fast, never dumped; its pass clocks settle
            # into the run's.
            self._ramp_reveal()
            self._transcribe_wall_done += self._transcribe_wall_current
            self._diarize_wall_done += self._diarize_wall_current
            self._transcribe_wall_current = 0.0
            self._diarize_wall_current = 0.0
            file_audio = payload.get("audio_seconds", 0.0)
            if file_audio and file_audio > 0:
                self._batch_audio_done += file_audio
            # Unconditional: a payload without audio seconds still ends
            # the file, and its in-hand figure with it.
            self._batch_audio_done_current = 0.0
        elif kind == "file_failed":
            path_str = payload["path"]
            self._run_files_failed += 1
            # Neither this file's audio nor its clock joins the run's
            # figures: the rate must price only what was produced.
            self._diarize_wall_current = 0.0
            self._transcribe_wall_current = 0.0
            self._batch_audio_done_current = 0.0
            error_msg = payload.get("error_message", "")
            if error_msg:
                self.file_errors[path_str] = error_msg
            self.set_tree_row(path_str, status=payload.get("status", FAILED))
        elif kind == "paused":
            # The session's clock already recorded the pause on its way
            # here; this branch owns only the display. The engine has now
            # answered the click, so the in-flight line stands down and the
            # pane shows everything produced before the hold.
            self._ack_pending = None
            self._flush_reveal()
            self.current_phase_var.set("Paused")
            self._show_run_paused(True)
            self._taskbar.set_state(TaskbarProgress.TBPF_PAUSED)
            self._update_banner("paused", presenter.banner_word("paused"))
        elif kind == "resumed":
            if self.pause_event.is_set() and self.current_phase_var.get() == "Paused":
                self.current_phase_var.set("Running")
                self._show_run_paused(False)
                self._taskbar.set_state(TaskbarProgress.TBPF_NORMAL)
                self._update_banner(
                    "running",
                    presenter.running_banner_word(self._surface_phase()))
        elif kind == "done":
            self._ensure_determinate_progress()
            self._ack_pending = None
            # The card is coming down; its line must not hold the last
            # promise for whatever reads the state later.
            self._run_time_left_var.set("")
            self._ramp_reveal()
            self.after(600, self._mark_run_transcript_read)
            self._stop_elapsed_ticker()
            self._stop_vram_ticker()
            self._current_file_path = None
            self.set_controls_running(False)
            wall_seconds = self._elapsed(self._job_wall_start)
            done_n = payload.get("done_count", 0)
            failed_n = payload.get("failed_count", 0)
            # Accumulate session stats
            self._session_audio_total += self._batch_audio_done
            self._session_wall_total += wall_seconds
            self._session_done_count += done_n
            self._session_failed_count += failed_n
            self._session_run_count += 1
            self._record_measured_rates()
            msg = presenter.run_summary(done_n, failed_n,
                                        cancelled=bool(payload.get("cancelled")),
                                        stopped=bool(payload.get("stopped")))
            summary_line = msg
            # Build completion stats
            stats = self._build_completion_stats(wall_seconds, done_n, failed_n)
            if stats:
                msg += f"\n{stats}"
            self.job_status_var.set(summary_line + (f"  ({format_hms(wall_seconds)} elapsed)" if wall_seconds > 0 else ""))
            self._last_job_wall = wall_seconds
            if payload.get("cancelled"):
                self.current_phase_var.set("Cancelled")
            elif payload.get("stopped"):
                self.current_phase_var.set("Stopped")
            else:
                self.current_phase_var.set("Finished")
            self.update_overall_summary()
            if payload.get("cancelled"):
                # The stale "Identifying speakers…" promise must not
                # survive into the ended state. Replaced only while the
                # pane holds no transcript; a transcript the run did
                # produce is put back beneath the result card.
                self._set_preview_placeholder("Transcription cancelled.")
            self._show_result_card(
                done_n, self._failed_paths(),
                ended_early=bool(payload.get("cancelled")
                                 or payload.get("stopped")),
                cancelled=bool(payload.get("cancelled")))
            # The Details panel settles on its line of record.
            self._refresh_run_details()
            self._show_plan_card()
            self._apply_app_state("complete",
                                  message=msg,
                                  done=done_n,
                                  failed=failed_n,
                                  wall_seconds=wall_seconds,
                                  cancelled=payload.get("cancelled", False),
                                  stopped=payload.get("stopped", False))
            self.log(msg)
        elif kind == "failed":
            self._ensure_determinate_progress()
            self._ack_pending = None
            self._flush_reveal()
            self._stop_elapsed_ticker()
            self._stop_vram_ticker()
            self._current_file_path = None
            self.set_controls_running(False)
            wall_seconds = self._elapsed(self._job_wall_start)
            self.job_status_var.set("Failed.")
            self.current_phase_var.set("Failed")
            self._last_job_wall = wall_seconds
            self.update_overall_summary()
            # Start is a control inside the plan card, so the window has to
            # be handed back the same way a finished run hands it back.
            self._hide_run_card()
            self._show_run_error(payload["message"])
            self._show_plan_card()
            self._apply_app_state("failed",
                                  message=f"Transcription failed: {payload['message']}",
                                  wall_seconds=wall_seconds)
            self.log(f"Transcription failed: {payload['message']}")
        elif kind == "fatal_error":
            # The worker thread crashed with an unhandled exception. Without this
            # branch the event is silently dropped: controls stay in the running
            # state forever and the sleep inhibitor is never released. Recover the
            # UI exactly like a fatal 'failed' run.
            self._ensure_determinate_progress()
            self._ack_pending = None
            self._flush_reveal()
            self._stop_elapsed_ticker()
            self._stop_vram_ticker()
            self._current_file_path = None
            self.set_controls_running(False)
            wall_seconds = self._elapsed(self._job_wall_start)
            self.job_status_var.set("Failed.")
            self.current_phase_var.set("Failed")
            self._last_job_wall = wall_seconds
            self.update_overall_summary()
            self._hide_run_card()
            msg = presenter.fatal_error_text(str(payload.get("code") or ""))
            self._show_run_error(msg)
            self._show_plan_card()
            self._apply_app_state("failed", message=msg, wall_seconds=wall_seconds)
            self.log(f"Fatal error: {msg}")

        # --- Recording events ---
        elif kind == "rec_text":
            text = payload.get("text", "").strip()
            # A sentence still being transcribed when dictation stopped can
            # land after live recording has been switched off, and the pane
            # it belongs in went with the feature. There is nowhere to put
            # it, so it is dropped rather than held out of sight.
            if text and self._experimental_recording_var.get():
                lang = payload.get("language", "")
                tag = "rtl" if lang == "he" else "ltr"
                # Follow the text only for a reader already at the bottom —
                # the same rule the batch preview keeps. A line arriving
                # while someone is scrolled up to re-read would drag them
                # away from what they are reading.
                at_bottom = self._rec_text.yview()[1] >= 0.98
                self._rec_text.insert(
                    "end", self._bidi_display(text, tag == "rtl") + "\n", tag)
                if at_bottom:
                    self._rec_text.see("end")
        elif kind == "rec_status":
            code = payload["code"]
            msg = presenter.rec_status_line(code, spec=payload.get("spec"),
                                            percent=payload.get("percent"))
            # A hot microphone is capture, not success/progress — it gets a
            # red recording dot, never green; "stopped" stays neutral.
            # Errors arrive on their own channel (rec_error).
            hot = code in ("speak_now", "transcribing", "model_preparing")
            self._rec_status_var.set(("● " + msg) if hot else msg)
            if hot:
                self._rec_status_label.configure(foreground=C.BTN_DESTRUCTIVE_FG)
            else:
                self._rec_status_label.configure(foreground=C.TEXT_SECONDARY)
        elif kind == "rec_error":
            msg = presenter.rec_error_text(str(payload.get("code") or ""),
                                           payload.get("error"))
            self._rec_status_var.set(f"Error: {msg}")
            self._rec_status_label.configure(foreground=self.CLR_ERROR_FG)
            logger.error("Recording error: %s", msg)
        elif kind == "rec_level":
            level = payload.get("level", 0.0)
            try:
                bar_width = max(0, int(self._rec_level_frame.winfo_width() * level))
                self._rec_level_bar.place_configure(width=bar_width)
            except (tk.TclError, ValueError):
                pass
        elif kind == "rec_stopped":
            # Recording finished — reset the Record button (kept disabled by
            # _stop_recording while the recorder threads wound down) and the
            # status, unless an error message is showing.
            self._reset_record_button()
            if self.record_button:
                self._set_button_enabled(self.record_button, True)
            # rec_stopped also arrives when a session ends on its own, with
            # no call to _stop_recording to clear the reference. Drop it here
            # so the next Record builds a fresh recorder.
            self._recorder = None
            self._set_recording_locked(False)
            # Start is a control inside the plan card, and dictation took
            # that card off the panel. It comes back above the dictation
            # pane, which stays: the text is only in that pane, and nothing
            # else on screen would offer it to copy or save.
            self._show_plan_card()
            # Every non-error status is stale once recording has stopped —
            # including "● Transcribing…" from a segment still in flight at
            # Stop, which would otherwise stay on screen over an idle app. An
            # error is the one status worth keeping, so it is recognised by the
            # label's own colour: matching status text would have to enumerate
            # every transient phrase, and miss any added later.
            showing_error = (str(self._rec_status_label.cget("foreground"))
                             == str(self.CLR_ERROR_FG))
            # finished=False means a sentence is still being transcribed and
            # the line above already says so. That line outranks "Recording
            # stopped", which would otherwise arrive on top of it and hide
            # the one piece of news the user is waiting for.
            finished = bool(payload.get("finished", True))
            if not showing_error and finished:
                self._rec_status_var.set("Recording stopped")
                self._rec_status_label.configure(foreground=C.TEXT_SECONDARY)
            self._rec_level_bar.place_configure(width=0)
        else:
            # An event kind with no branch above is dropped, and a dropped
            # terminal event would leave the controls locked. Every kind —
            # the core registry plus _UI_EVENT_KINDS — is handled; this
            # records one that is not, naming which contract it escaped.
            registered = (kind in EVENT_KINDS
                          or kind in self._UI_EVENT_KINDS)
            logger.warning("Unhandled%s event kind: %s",
                           "" if registered else " unregistered", kind)

    # Worker methods (run_transcription_worker, load_model, transcribe_*,
    # write_outputs) live in hebrewscribe.core.worker; hardware probes in
    # hebrewscribe.core.hw. The session (core/session.py) is the run's
    # QueueHost; the app only drains its event queue.

    def open_output_folder(self) -> None:
        path = self.output_dir_var.get().strip()
        if not path:
            messagebox.showinfo(
                "No output folder yet",
                "No output folder is set. Add a file — the folder defaults to "
                "the first file's location — or choose one from the \"Save "
                "to\" row of the plan.",
                parent=self)
            return
        p = Path(path)
        if not p.exists():
            messagebox.showerror("Folder not found", "Output folder does not exist.", parent=self)
            return
        self._hand_to_file_manager(p, "Could not open the output folder")

    def log(self, message: str, level: str = "info") -> None:
        """Write one line of the run's account of itself to the log file.

        The level reads only the head of the message — the text before the
        first colon, quoted spans removed. Worker templates put file names
        after a colon ("Transcribing: <name>"), and a file whose name happens
        to contain "error" or "failed" must not be reported as one.
        """
        if level == "info":
            head = re.sub(r"'[^']*'", "", message).split(":", 1)[0].lower()
            if "error" in head or "failed" in head or "traceback" in head:
                level = "error"
            elif "warning" in head or "warn" in head:
                level = "warning"
        getattr(logger, level, logger.info)("%s", message.rstrip())

    # Where the About dialog leads. One table, so what a tile names and what
    # it opens cannot drift apart.
    _ABOUT_WEBSITE = "https://yevgeniyglider.com/hebrewscribe/"
    _ABOUT_WEBSITE_HE = "https://yevgeniyglider.com/he/hebrewscribe/"
    _ABOUT_REPOSITORY = "https://github.com/yevgeniyglider/HebrewScribe"
    _ABOUT_LICENSE_ONLINE = (
        "https://github.com/yevgeniyglider/HebrewScribe/blob/main/LICENSE")
    _ABOUT_THIRD_PARTY_ONLINE = (
        "https://github.com/yevgeniyglider/HebrewScribe/blob/main/"
        "THIRD-PARTY-LICENSES.md")
    _STORE_LISTING = "https://apps.microsoft.com/detail/9PBS32VWZPBB"
    _STORE_REVIEW = "ms-windows-store://review/?ProductId=9PBS32VWZPBB"

    @staticmethod
    def _store_review_available() -> bool:
        """Whether this run can be rated on the Microsoft Store.

        The packaged Windows build is the one the Store lists; a run from
        source, or on another platform, has no listing to rate.
        """
        return sys.platform == "win32" and bool(getattr(sys, "frozen", False))

    @staticmethod
    def _open_bundled_or_online(filename: str, url: str) -> None:
        """Open a document shipped beside the program, or its online copy.

        A packaged build carries the file at its bundle root; a source
        checkout carries it at the repository root.
        """
        base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__)))))
        path = os.path.join(base, filename)
        if os.path.isfile(path):
            _open_path(path)
        else:
            webbrowser.open(url)

    def _quiet_link(self, parent: tk.Widget, text: str, command,
                    background: str) -> tk.Label:
        """A text action in the foot's own manner: tertiary at rest, accent
        under the pointer. Returned unpacked, on the ground it is given."""
        link = tk.Label(parent, text=text, font=self.FONT_SMALL,
                        background=background, foreground=C.TEXT_TERTIARY,
                        cursor="hand2")
        link.bind("<Button-1>", lambda _e: command())
        link.bind("<Enter>", lambda _e: link.configure(foreground=C.ACCENT))
        link.bind("<Leave>",
                  lambda _e: link.configure(foreground=C.TEXT_TERTIARY))
        return link

    def _about_illustration(self, parent: tk.Widget, width: int) -> tk.Canvas:
        """Sound becoming Hebrew text: a run of bars fading toward a thin
        arrow, and the word for transcription at the far edge.

        Drawn rather than loaded, so it follows the display's scale and
        needs no image file.
        """
        _s = self._s
        height = _s(52)
        canvas = tk.Canvas(parent, width=width, height=height,
                           background=C.BG_PRIMARY, highlightthickness=0,
                           borderwidth=0)
        heights = (8, 14, 22, 30, 40, 26, 18, 34, 44, 30, 16, 24,
                   38, 28, 12, 20, 32, 22, 10, 16, 26, 14)
        fills = ([C.ACCENT] * 16 + [C.CHIP_UNDERLINE] * 2
                 + [C.ACCENT_FADED] * 2 + [C.STATUS_RUNNING_BG] * 2)
        mid = height / 2
        for i, (bar, fill) in enumerate(zip(heights, fills)):
            x = _s(11 * i)
            canvas.create_rectangle(x, mid - _s(bar) / 2,
                                    x + _s(6), mid + _s(bar) / 2,
                                    fill=fill, outline="")
        stroke = max(1, _s(1))
        head = _s(292)
        canvas.create_line(_s(262), mid, head, mid,
                           fill=C.TEXT_DISABLED, width=stroke,
                           capstyle="round")
        canvas.create_line(head - _s(5), mid - _s(4), head, mid,
                           head - _s(5), mid + _s(4),
                           fill=C.TEXT_DISABLED, width=stroke,
                           joinstyle="round", capstyle="round")
        canvas.create_text(width, mid, text="\u200f" "תמלול" "\u200f",
                           anchor="e",
                           font=(SYSTEM_FONT, _fs(20), "bold"),
                           fill=C.TEXT_PRIMARY)
        return canvas

    def _about_icon_image(self):
        """The app icon for the nameplate, kept on the app so Tk keeps it.

        The 64 px rendering is halved for displays up to 125%, where the
        plate is drawn for a 32 px mark; from 150% up it is shown whole.
        """
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "icon-64.png")
        if not os.path.isfile(path):
            return None
        try:
            img = tk.PhotoImage(file=path)
            if self._dpi_scale < 1.5:
                img = img.subsample(2, 2)
        except tk.TclError:
            return None
        self._about_icon = img
        return img

    def _about_nameplate(self, parent: tk.Widget, version: str) -> tk.Frame:
        """The identity, on one card: icon, name, version, author, licences."""
        _s = self._s
        bg = C.BG_CARD
        plate = tk.Frame(parent, background=bg, highlightthickness=1,
                         highlightbackground=C.BORDER_CARD,
                         highlightcolor=C.BORDER_CARD)
        inner = tk.Frame(plate, background=bg)
        inner.pack(fill="x", padx=_s(12), pady=_s(10))
        icon = self._about_icon_image()
        if icon is not None:
            tk.Label(inner, image=icon, background=bg).pack(
                side="left", padx=(0, _s(10)))
        text = tk.Frame(inner, background=bg)
        text.pack(side="left", fill="x", expand=True)
        name_row = tk.Frame(text, background=bg)
        name_row.pack(fill="x")
        tk.Label(name_row, text=APP_TITLE, font=self.FONT_HEADLINE,
                 background=bg, foreground=C.TEXT_PRIMARY).pack(side="left")
        tk.Label(name_row, text=version, font=self.FONT_SMALL,
                 background=bg, foreground=C.TEXT_MUTED).pack(
            side="left", padx=(_s(8), 0))
        sub = tk.Frame(text, background=bg)
        sub.pack(fill="x", pady=(_s(3), 0))
        tk.Label(sub, text="by Yevgeniy Glider", font=self.FONT_SMALL,
                 background=bg, foreground=C.TEXT_TERTIARY).pack(side="left")
        links = (
            ("MIT license", lambda: self._open_bundled_or_online(
                "LICENSE", self._ABOUT_LICENSE_ONLINE)),
            ("Third-party licenses", lambda: self._open_bundled_or_online(
                "THIRD-PARTY-LICENSES.md", self._ABOUT_THIRD_PARTY_ONLINE)),
        )
        for label, command in links:
            tk.Label(sub, text="·", font=self.FONT_SMALL, background=bg,
                     foreground=C.TEXT_TERTIARY).pack(side="left",
                                                      padx=_s(6))
            self._quiet_link(sub, label, command, bg).pack(side="left")
        return plate

    def _about_tile(self, parent: tk.Widget, icon_name: str, glyph: str,
                    label: str, command) -> tk.Frame:
        """One destination: a glyph over a label, the whole face live.

        The glyph is the rendered icon *icon_name*, or the text *glyph*
        where there is no icon to render. Tab reaches the tile and Return
        or Space presses it, so every destination has a keyboard route.
        """
        _s = self._s
        tile = tk.Frame(parent, background=C.BG_PRIMARY, cursor="hand2",
                        takefocus=1, highlightthickness=1,
                        highlightbackground=C.BORDER_CARD,
                        highlightcolor=C.ACCENT)
        # The glyph sits in a box the size of a rendered icon whether it is
        # an image or a letter, so the four labels share one baseline.
        slot = tk.Frame(tile, width=_s(24), height=_s(24),
                        background=C.BG_PRIMARY, cursor="hand2")
        slot.pack(pady=(_s(11), 0))
        slot.pack_propagate(False)
        image = load_icon(icon_name, self._dpi_scale) if icon_name else None
        if image is not None:
            mark = tk.Label(slot, image=image, background=C.BG_PRIMARY,
                            cursor="hand2")
        else:
            mark = tk.Label(slot, text=glyph,
                            font=(SYSTEM_FONT, _fs(13), "bold"),
                            background=C.BG_PRIMARY,
                            foreground=C.TEXT_SECONDARY, cursor="hand2")
        mark.place(relx=0.5, rely=0.5, anchor="center")
        caption = tk.Label(tile, text=label, font=self.FONT_SMALL,
                           background=C.BG_PRIMARY, foreground=C.TEXT_PRIMARY,
                           cursor="hand2")
        caption.pack(pady=(_s(4), _s(10)))
        widgets = [tile, slot, mark, caption]

        def paint(colour: str) -> None:
            for widget in widgets:
                widget.configure(background=colour)

        def press(_event=None) -> str:
            command()
            return "break"

        for widget in widgets:
            widget.bind("<Enter>", lambda _e: paint(C.CARD_HOVER_BG))
            widget.bind("<Leave>", lambda _e: paint(C.BG_PRIMARY))
            widget.bind("<Button-1>", press)
        tile.bind("<Return>", press)
        tile.bind("<space>", press)
        return tile

    def _show_about_dialog(self) -> None:
        """Show the About dialog: the promise first, then the identity, then
        where to go.

        The headline states what the product is built on. The nameplate
        carries the name, version, author and licences. Four tiles lead to
        the website in each language, the repository, and the Store listing.
        Nothing here counts or prompts: the offer to rate the app is made
        once, in this dialog, and nowhere else.
        """
        from hebrewscribe import __version__
        _s = self._s
        dlg = tk.Toplevel(self)
        dlg.withdraw()
        dlg.title(f"About {APP_TITLE}")
        dlg.resizable(False, False)
        dlg.transient(self)
        dlg.configure(background=C.BG_PRIMARY)
        if self._icon_path:
            dlg.iconbitmap(self._icon_path)
        body = tk.Frame(dlg, background=C.BG_PRIMARY)
        body.pack(fill="both", expand=True, padx=_s(24),
                  pady=(_s(20), _s(14)))
        width = _s(472)

        tk.Label(body, text="Everything happens on this computer.",
                 font=(SYSTEM_FONT, _fs(15), "bold"),
                 background=C.BG_PRIMARY, foreground=C.TEXT_PRIMARY,
                 anchor="w", justify="left").pack(fill="x")
        tk.Label(body,
                 text=("The models are stored here, recordings are never "
                       "uploaded, and there is no account and no usage "
                       "telemetry. Once a model is downloaded, "
                       f"{APP_TITLE} works with the network off."),
                 font=self.FONT_LABEL, background=C.BG_PRIMARY,
                 foreground=C.TEXT_SECONDARY, anchor="w", justify="left",
                 wraplength=width).pack(fill="x", pady=(_s(6), 0))
        self._about_illustration(body, width).pack(
            anchor="w", pady=(_s(14), 0))
        self._about_nameplate(body, __version__).pack(
            fill="x", pady=(_s(16), 0))

        tiles = tk.Frame(body, background=C.BG_PRIMARY)
        tiles.pack(fill="x", pady=(_s(10), 0))
        for column in range(4):
            tiles.columnconfigure(column, weight=1, uniform="tile")

        specs = (
            ("globe", "", "Website", self._ABOUT_WEBSITE),
            ("", "א", "בעברית", self._ABOUT_WEBSITE_HE),
            ("code", "", "GitHub", self._ABOUT_REPOSITORY),
            ("store", "", "Microsoft Store", self._STORE_LISTING),
        )
        for column, (icon_name, glyph, label, url) in enumerate(specs):
            tile = self._about_tile(tiles, icon_name, glyph, label,
                                    lambda url=url: webbrowser.open(url))
            tile.grid(row=0, column=column, sticky="nsew",
                      padx=(0 if column == 0 else _s(8), 0))

        tk.Frame(body, background=C.BORDER_CARD, height=1).pack(
            fill="x", pady=(_s(12), _s(10)))
        foot = tk.Frame(body, background=C.BG_PRIMARY)
        foot.pack(fill="x")
        if self._store_review_available():
            self._quiet_link(foot, "Rate on the Microsoft Store",
                             lambda: webbrowser.open(self._STORE_REVIEW),
                             C.BG_PRIMARY).pack(side="left")
        self._make_button(foot, text="OK", command=dlg.destroy,
                          variant="primary", padx=26).pack(side="right")
        self._bind_dialog_dismiss(dlg, dlg.destroy)
        self._center_dialog(dlg)
        dlg.grab_set()

    def save_config_from_ui(self) -> None:
        self.config_data["last_output_dir"] = self.output_dir_var.get().strip()
        self.config_data["last_backend"] = self.backend_var.get().strip()
        self.config_data["last_language"] = self.language_var.get().strip()
        # Persist per-language model choice for smart restoration. The spec
        # behind the label is what is stored — a repository id or path stays
        # valid however the display later renames things. A label the map
        # does not know (mid-refresh) keeps the previously saved value.
        lang = self.language_var.get().strip()
        model_spec = self.model_map.get(self.model_var.get())
        if lang and model_spec:
            self.config_data[f"last_model_{lang}"] = model_spec
        self.config_data["last_task"] = self.task_var.get().strip()
        self.config_data["last_device"] = self.device_var.get().strip()
        self.config_data["last_compute_type"] = self.compute_type_var.get().strip()
        # A mid-edit or non-numeric entry keeps the previously saved value —
        # this runs from tk callbacks (recording toggle, window close) where a
        # bare int() would raise into the crash dialog.
        try:
            self.config_data["last_beam_size"] = int(self.beam_size_var.get())
        except (ValueError, TypeError):
            pass
        self.config_data["last_vad_filter"] = self.vad_var.get()
        self.config_data["last_condition_on_previous_text"] = self.condition_on_previous_text_var.get()
        try:
            self.config_data["last_batch_size"] = int(self.batch_size_var.get())
        except (ValueError, TypeError):
            pass
        self.config_data["last_speed_preset"] = self.speed_preset_var.get()
        self.config_data["last_formats"] = [fmt for fmt, var in self.format_vars.items() if var.get()]
        self.config_data["prevent_sleep"] = self.prevent_sleep_var.get()
        self.config_data["experimental_recording"] = self._experimental_recording_var.get()
        self.config_data["overwrite_outputs"] = self.overwrite_outputs_var.get()
        # Live dictation clears the checkbox for its duration; the held
        # preference is what belongs in the config, not the cleared box.
        self.config_data["last_diarize"] = (
            self.diarize_var.get() if self._diarize_before_recording is None
            else self._diarize_before_recording)
        try:
            self.config_data["last_num_speakers"] = int(
                self.num_speakers_var.get())
        except (ValueError, TypeError):
            pass
        self.config_data["diarize_device"] = self.diarize_device_var.get().strip()
        self.save_config()

    def save_config(self) -> None:
        save_config(self.config_data)


def _enable_dpi_awareness() -> None:
    """Tell Windows this process renders at native DPI (no bitmap scaling).

    Must be called before any tkinter window is created.  No-op on
    non-Windows platforms or if the call fails (e.g. older Windows).
    """
    if sys.platform != "win32":
        return
    try:
        import ctypes
        # PROCESS_PER_MONITOR_DPI_AWARE = 2 (best; per-monitor scaling)
        # Falls back to PROCESS_SYSTEM_DPI_AWARE = 1 on older builds.
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except (AttributeError, OSError):
            ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass  # non-critical; app just stays bitmap-scaled


def _report_startup_failure() -> None:
    """Tell the user the app could not open, and where the reason is written.

    Runs when there is no window to attach to, so it builds a throwaway root
    of its own. Every step is optional: if the display cannot be reached at
    all, the log file is the whole report.
    """
    try:
        root = tk.Tk()
        root.title(APP_TITLE)
        # Left on screen, small and empty: a dialog anchored to a hidden
        # window is itself hidden on some platforms, and this is the one
        # message that has to be seen.
        root.geometry("320x120")
        try:
            messagebox.showerror(
                APP_TITLE,
                f"{APP_TITLE} could not open.\n\n"
                f"The reason was written to:\n{get_log_dir()}",
                parent=root,
            )
        finally:
            root.destroy()
    except Exception:
        logger.debug("Could not show the startup failure message", exc_info=True)


def main() -> None:
    setup_logging()
    _enable_dpi_awareness()

    # Global exception hooks — catch anything that slips past try/except
    _original_excepthook = sys.excepthook

    def _global_excepthook(exc_type, exc_value, exc_tb):
        import traceback as _tb
        logger.critical(
            "Unhandled exception:\n%s",
            "".join(_tb.format_exception(exc_type, exc_value, exc_tb)),
        )
        _original_excepthook(exc_type, exc_value, exc_tb)

    sys.excepthook = _global_excepthook

    def _thread_excepthook(args):
        if args.exc_type is SystemExit:
            return
        logger.critical(
            "Unhandled exception in thread %s",
            args.thread.name if args.thread else "unknown",
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )

    threading.excepthook = _thread_excepthook

    try:
        app = TranscriberApp()
    except Exception:
        # The window is built hidden and shown only once it is complete, so
        # without this a failure here would end the launch with nothing on
        # screen at all.
        logger.critical("HebrewScribe could not start", exc_info=True)
        _report_startup_failure()
        raise
    app.mainloop()


if __name__ == "__main__":
    main()
