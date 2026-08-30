import logging
import os
import queue
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import tkinter as tk
from tkinter import filedialog, font as tkfont, messagebox, ttk

from hebrewscribe.core.utils import (
    AUDIO_EXTENSIONS, LANGUAGE_OPTIONS, OUTPUT_FORMATS,
    plural, shorten,
    is_package_installed,
    ffmpeg_available, probe_duration_seconds, probe_output_dir,
    download_percent,
    format_hms, get_log_dir, setup_logging,
)
from hebrewscribe.ui.format import (
    LANGUAGE_DISPLAY, SYSTEM_FONT, _open_path, bidi_name, reveal_path,
)
from hebrewscribe.core.events import EVENT_KINDS
from hebrewscribe.core.outputs import clear_temp_file, write_atomic
from hebrewscribe.core.session import (
    CANCELLED, DONE, FAILED, QUEUED, RUNNING, STATUS_CODES,
    FileQueue, TranscriptionSession,
)
from hebrewscribe.ui import presenter
from hebrewscribe.core.settings import (
    CONFIG_DEFAULTS, SPEED_PRESETS as ENGINE_SPEED_PRESETS, load_config,
    save_config,
)
from hebrewscribe.core.models import (
    OPENAI_MODELS, FASTER_WHISPER_MODELS, KNOWN_MODELS,
    detect_openai_cached_models,
    detect_faster_whisper_local_models,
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
from hebrewscribe.ui.theme import install_modern_theme, Colors as C, _fs, PAD_CARD_INNER_X, PAD_CARD_INNER_Y, PAD_TOOLBAR_GAP, PAD_SECTION_BELOW
from hebrewscribe.ui.icons import load_icon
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
    "#0": (232, 120),
    "length": (80, 60),
    "status": (120, 100),
    "transcript": (80, 70),
}

# The row whose transcript the pane is showing. Not an engine status: it
# says what the display is doing, and only a finished file can be read.
READING = "reading"

# Where the Transcript column lands in a click. A ttk.Treeview cannot host a
# widget, so the column's offer is text and the click is placed by column.
TRANSCRIPT_COLUMN = "#3"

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

# The plan card's rows, and the chip key each one's value carries. The keys
# are the card's own: the settings sentence rebuilds its chips whenever a
# setting changes, so a key shared between the two surfaces would leave one
# of them pointing at a widget that no longer exists.
PLAN_CHIPS = {
    "Language": "plan_language",
    "Accuracy": "plan_accuracy",
    "Speakers": "plan_speakers",
    "Save as": "plan_formats",
    "Save to": "plan_save_to",
}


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
    """True when enough of the queue sits outside the view to be worth a bar.

    Reads the same on either axis: ``viewport_px`` is the tree's width for the
    horizontal bar and its height for the vertical one.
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


# ---------------------------------------------------------------------------
# Structured log data model
# ---------------------------------------------------------------------------

@dataclass
class LogEntry:
    """A single log event with semantic metadata for structured display."""
    timestamp: float
    time_str: str
    message: str
    level: str = "info"          # "debug" | "info" | "warning" | "error"
    phase: str = "user"          # "setup" | "file" | "results" | "user" | "system"
    run_id: int = 0              # which run (1-based)
    file_path: Optional[str] = None  # associated file, if any
    raw_only: bool = False       # True = show only in Raw view


# Messages matching these patterns are suppressed from Activity view
_SYSTEM_NOISE_PATTERNS = (
    "Model list refreshed for backend:",
)


def _classify_log_phase(message: str, current_phase: str) -> tuple:
    """Classify a log message into (phase, raw_only) based on content.

    Returns a tuple of (phase_str, raw_only_bool).
    """
    low = message.lower()

    # System noise — suppress from Activity
    for pattern in _SYSTEM_NOISE_PATTERNS:
        if pattern.lower() in low:
            return "system", True

    # Tracebacks — raw-only (too verbose for Activity view)
    if low.startswith("traceback (most recent"):
        return current_phase, True

    # Setup-phase messages
    if (low.startswith("loading ") or low.startswith("device:") or
            low.startswith("model loaded") or low.startswith("model already cached") or
            low.startswith("downloading model") or low.startswith("download complete")):
        return "setup", False

    # File-phase messages (including recovery sub-events)
    if (low.startswith("transcribing:") or low.startswith("pre-converted") or
            low.startswith("output renamed") or low.startswith("done:") or
            low.startswith("done (after recovery)") or
            low.startswith("error in ") or low.startswith("retrying:") or
            low.startswith("detected model corruption") or
            low.startswith("model cache appears corrupt") or
            low.startswith("model reloaded") or
            low.startswith("recovery failed")):
        return "file", False

    # Results-phase messages
    if low.startswith("finished.") or low.startswith("cancelled.") or low.startswith("stopped"):
        return "results", False

    return current_phase, False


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
            _base = getattr(sys, '_MEIPASS', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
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
        self._chip_labels: Dict[str, tk.Label] = {}
        self._chip_menu = None

        self.model_map: Dict[str, str] = {}
        # Language affinity per offered label, recorded from each model's
        # identity when the list is built — labels are never parsed for it.
        self.model_langs: Dict[str, Optional[str]] = {}
        self.file_items: Dict[str, str] = {}
        self.file_errors: Dict[str, str] = {}  # path -> error message for failed files
        # path -> the transcripts the run wrote for it, in the order they
        # were written; what the row's "Show" reveals.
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

        # Breathing line vars (single composed line per card)
        self.file_breathing_var = tk.StringVar(value="")
        self.batch_identity_var = tk.StringVar(value="0 files")
        self.batch_breathing_var = tk.StringVar(value="")

        # Internal state for compose functions (no visible labels)
        self._current_lang: str = ""
        self._last_file_speed: Optional[float] = None
        self._last_file_eta: Optional[str] = None
        # Whether this run identifies speakers, fixed at Start.
        self._run_diarize: bool = False
        # The same estimate in seconds: the run card says it in words.
        self._last_file_eta_s: Optional[float] = None
        self._last_file_elapsed_s: float = 0.0
        self._last_batch_speed: Optional[float] = None
        self._last_batch_eta_s: Optional[float] = None
        self._last_job_wall: float = 0.0
        self._last_finished_file_path: Optional[str] = None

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
        self._batch_wall_start: float = 0.0    # wall-clock start of batch

        # Session-level accumulators (across multiple runs)
        self._session_audio_total: float = 0.0
        self._session_wall_total: float = 0.0
        self._session_done_count: int = 0
        self._session_failed_count: int = 0
        self._session_run_count: int = 0

        # Elapsed ticker (1-second independent refresh)
        self._elapsed_ticker_id: Optional[str] = None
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
        # The file the text panel is showing, when it is showing one file's
        # finished transcript rather than the run's live stream.
        self._reading_path: Optional[str] = None

        # The dictation text as last written to disk; "" until a save.
        self._rec_saved_text: str = ""

        # GPU / device info
        self.device_info_var = tk.StringVar(value="")

        # Structured log state
        self._log_entries: List[LogEntry] = []
        self._log_run_id: int = 0           # incremented each start_transcription
        self._log_current_phase: str = "user"  # tracks phase context for ambiguous messages
        self._log_current_file: Optional[str] = None  # file_path of file being transcribed
        # Activity tree node tracking (populated by the _activity_* handlers)
        self._activity_setup_node: str = ""
        self._activity_files_node: str = ""
        self._activity_file_nodes: Dict[str, str] = {}
        self._activity_results_node: str = ""
        self._activity_files_done: int = 0
        self._activity_files_failed: int = 0
        self._activity_files_total: int = 0
        self._activity_log_view: str = "activity"  # "activity" or "raw"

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
        self.after(120, self.process_event_queue)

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
            dlg.title(f"{APP_TITLE} \u2014 Unexpected Error")
            dlg.resizable(True, True)
            dlg.transient(self)
            dlg.grab_set()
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

            # Center on parent
            dlg.update_idletasks()
            x = self.winfo_x() + (self.winfo_width() - dlg.winfo_width()) // 2
            y = self.winfo_y() + (self.winfo_height() - dlg.winfo_height()) // 2
            dlg.geometry(f"+{max(0, x)}+{max(0, y)}")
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
        "destructive": {
            "bg": C.BG_PRIMARY, "fg": C.BTN_DESTRUCTIVE_FG,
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
        back to text-only (zero regression).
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
            takefocus=0,
        )
        defaults.update(kwargs)
        btn = tk.Button(parent, text=text, command=command, **defaults)
        btn._btn_colors = colors  # type: ignore[attr-defined]

        # Load icon if requested
        if icon_name:
            img = load_icon(icon_name, self._dpi_scale)
            if img is not None:
                compound = "left" if text else "center"
                btn.configure(image=img, compound=compound)
                if text:
                    btn.configure(padx=8)  # tighter padding with icon
                btn._icon_ref = img  # type: ignore[attr-defined]  # prevent GC

        def on_enter(e):
            if str(btn.cget("state")) != "disabled":
                btn.configure(background=colors["hover_bg"])

        def on_leave(e):
            if str(btn.cget("state")) != "disabled":
                btn.configure(background=colors["bg"])

        btn.bind("<Enter>", on_enter)
        btn.bind("<Leave>", on_leave)

        return btn

    def _set_button_enabled(self, btn: tk.Button, enabled: bool) -> None:
        """Enable/disable a styled button, updating colors to match."""
        colors = getattr(btn, "_btn_colors", self._BTN_STYLES["secondary"])
        if enabled:
            btn.configure(state="normal", background=colors["bg"],
                         foreground=colors["fg"])
        else:
            btn.configure(state="disabled", background=colors["disabled_bg"],
                         foreground=colors["disabled_fg"])

    def _build_ui(self) -> None:
        # === STATUS BAR: thin bar at the very bottom ===
        status_border = ttk.Frame(self)
        status_border.pack(side="bottom", fill="x")
        ttk.Separator(status_border, orient="horizontal").pack(fill="x")
        self._status_bar = ttk.Frame(status_border, padding=(10, 4))
        self._status_bar.pack(fill="x")
        # RIGHT: About — always rightmost, packed first to claim the edge
        about_label = ttk.Label(self._status_bar, text="About", font=self.FONT_LABEL,
                                foreground=C.TEXT_TERTIARY, cursor="hand2")
        about_label.pack(side="right")
        about_label.bind("<Button-1>", lambda e: self._show_about_dialog())
        about_label.bind("<Enter>", lambda e: about_label.configure(foreground=C.ACCENT))
        about_label.bind("<Leave>", lambda e: about_label.configure(foreground=C.TEXT_TERTIARY))
        # LEFT: device info, readiness issues, file count — all left-anchored
        self._statusbar_left = ttk.Label(self._status_bar, textvariable=self.device_info_var,
                                          font=self.FONT_LABEL, foreground=C.TEXT_SECONDARY)
        self._statusbar_left.pack(side="left")
        # Neutral by default: pre-flight hints ("No audio files added") are
        # not errors; _check_readiness switches to error red only for
        # genuinely invalid input.
        self.readiness_label = ttk.Label(self._status_bar, textvariable=self.readiness_var,
                                          foreground=C.TEXT_TERTIARY, font=self.FONT_LABEL)
        self.readiness_label.pack(side="left", padx=(16, 0))
        self._statusbar_right = ttk.Label(self._status_bar, text="",
                                           font=self.FONT_LABEL, foreground=C.TEXT_SECONDARY)
        self._statusbar_right.pack(side="left", padx=(16, 0))

        # === ACTION BAR (pinned above status bar) ===
        # Action bar shadow (3-frame gradient for depth)
        for shadow_color in (C.SHADOW_LIGHT, C.SHADOW_MED, C.SHADOW_DARK):
            tk.Frame(self, background=shadow_color, height=1).pack(side="bottom", fill="x")
        action_bar = ttk.Frame(self, padding=(16, 10))
        action_bar.pack(side="bottom", fill="x")

        # Record button — live mic transcription (experimental, opt-in via Settings)
        if _HAS_SOUNDDEVICE:
            self.record_button = self._make_button(
                action_bar, text="  Record  ",
                command=self._toggle_recording, variant="secondary",
                font=self.FONT_START, pady=10, padx=16,
            )
            if self._experimental_recording_var.get():
                self.record_button.pack(side="left", padx=(0, 8))
        else:
            self.record_button = None

        # Run controls — hidden when idle, shown when running
        self._run_controls = ttk.Frame(action_bar)
        # NOT packed initially — shown by _show_run_controls()
        self.pause_button = self._make_button(self._run_controls, text="Pause", command=self.pause_processing)
        self.pause_button.pack(side="left")
        self.resume_button = self._make_button(self._run_controls, text="Resume", command=self.resume_processing)
        self.resume_button.pack(side="left", padx=(6, 0))
        self.stop_button = self._make_button(self._run_controls, text="Stop after current", command=self.request_stop_after_current)
        self.stop_button.pack(side="left", padx=(6, 0))

        # Cancel button — separated from safe controls with extra gap
        self.cancel_button = self._make_button(action_bar, text="Cancel", command=self.request_cancel_now, variant="destructive")
        # NOT packed initially — shown alongside _run_controls when running

        # Post-completion controls — hidden until batch finishes
        self._done_controls = ttk.Frame(action_bar)
        # NOT packed initially — shown after batch completes
        self._retry_btn = self._make_button(self._done_controls, text="Retry failed", command=self._retry_failed)
        self._retry_btn.pack(side="left", padx=(0, 6))

        self._open_out_btn = self._make_button(
            action_bar, text="Open output folder", command=self.open_output_folder)
        self._open_out_btn.pack(side="right")
        # No output folder is set until the first file is added; keep the
        # button disabled until there is something to open.
        self._set_button_enabled(self._open_out_btn, False)
        self.output_dir_var.trace_add(
            "write",
            lambda *_: self._set_button_enabled(
                self._open_out_btn, bool(self.output_dir_var.get().strip())))
        # Seed from the current value: output_dir_var is restored from config
        # before the UI is built, so the trace never fires for a returning
        # user and the button would stay dead all session.
        self._set_button_enabled(
            self._open_out_btn, bool(self.output_dir_var.get().strip()))

        # === MAIN CONTENT ===
        self._root_frame = ttk.Frame(self, padding=(16, 12, 16, 0))
        self._root_frame.pack(fill="both", expand=True)
        root = self._root_frame

        # --- Footer: settings bar pinned to the bottom of the content area ---
        # Packed first (side="bottom") so the PanedWindow can expand to fill
        # everything above it.  Settings are secondary to the queue/run panels.
        self._footer_frame = ttk.Frame(root)
        self._footer_frame.pack(side="bottom", fill="x")

        # --- Header: banner only (state indicator, shown during transcription) ---
        self._header_frame = ttk.Frame(root)
        self._header_frame.pack(fill="x")

        # --- Settings: single compact bar, lives inside the footer ---
        self._settings_container = ttk.Frame(self._footer_frame)
        self._settings_container.pack(fill="x")

        _CARD_BG = C.BG_CARD
        self._CARD_BG = _CARD_BG
        settings_card = tk.Frame(self._settings_container, background=_CARD_BG,
                                 highlightbackground=C.BORDER_CARD, highlightthickness=1)
        settings_card.pack(fill="x", pady=(6, 0))
        settings_inner = tk.Frame(settings_card, background=_CARD_BG, padx=4, pady=8)
        settings_inner.pack(fill="x")

        # Single row: Language | model info | Output folder + Browse | Advanced
        settings_row = tk.Frame(settings_inner, background=_CARD_BG)
        settings_row.pack(fill="x")

        # -- Language --
        tk.Label(settings_row, text="Language", font=self.FONT_LABEL,
                 background=_CARD_BG, foreground=C.TEXT_PRIMARY).grid(row=0, column=0, sticky="w", padx=(0, 6))
        self._lang_display_var = tk.StringVar(
            value=LANGUAGE_DISPLAY.get(self.language_var.get(), self.language_var.get()))
        lang_display_values = [LANGUAGE_DISPLAY.get(c, c) for c in LANGUAGE_OPTIONS]
        self.language_combo = ttk.Combobox(
            settings_row, textvariable=self._lang_display_var, state="readonly",
            values=lang_display_values, width=14)
        # ipady lifts entry/combobox to the icon buttons' ~35px height so the
        # options row sits on a single control height.
        self.language_combo.grid(row=0, column=1, sticky="w", ipady=self._s(4))
        self.language_combo.bind("<<ComboboxSelected>>", lambda e: self._on_language_display_changed())

        # The model follows from the language, so this is a static line and not
        # a picker: the model stays an implementation detail. It is named here
        # rather than only in a tooltip because a first-use download runs to
        # gigabytes, which the user is entitled to see before starting a run.
        self._model_info_var = tk.StringVar(value="")
        tk.Label(settings_row, textvariable=self._model_info_var,
                 font=self.FONT_SMALL, background=_CARD_BG,
                 foreground=C.TEXT_TERTIARY, anchor="w").grid(
            row=1, column=0, columnspan=2, sticky="w", pady=(2, 0))
        self.model_var.trace_add("write", lambda *_: self._update_model_info_line())

        # -- Separator --
        sep = tk.Frame(settings_row, background=C.BORDER_SEPARATOR, width=1, height=20)
        sep.grid(row=0, column=2, padx=(12, 12), sticky="ns")

        # -- Output folder --
        tk.Label(settings_row, text="Output", font=self.FONT_LABEL,
                 background=_CARD_BG, foreground=C.TEXT_PRIMARY).grid(row=0, column=3, sticky="w", padx=(0, 6))
        ttk.Entry(settings_row, textvariable=self.output_dir_var).grid(row=0, column=4, sticky="we", ipady=self._s(4))
        self._browse_btn = self._make_button(settings_row, text="Browse", command=self.choose_output_dir, icon_name="browse")
        self._browse_btn.grid(row=0, column=5, padx=(6, 0))

        # -- Identify speakers (only when the diarization engine is present) --
        if _HAS_PYANNOTE:
            self.diarize_check = ttk.Checkbutton(
                settings_row, text="Identify speakers",
                variable=self.diarize_var,
            )
            self.diarize_check.grid(row=0, column=6, padx=(12, 0))
        else:
            self.diarize_check = None

        # -- Keep awake --
        self._keep_awake_check = ttk.Checkbutton(
            settings_row, text="Keep awake",
            variable=self.prevent_sleep_var,
        )
        self._keep_awake_check.grid(row=0, column=7, padx=(12, 0))

        # -- Advanced gear --
        self._adv_btn = self._make_button(settings_row, text="Settings\u2026", command=self._open_advanced_dialog, icon_name="gear")
        self._adv_btn.grid(row=0, column=8, padx=(12, 0))

        # Output entry stretches to fill available space
        settings_row.columnconfigure(4, weight=1)

        # Hidden combobox keeps model_combo["values"] in sync for any code reading it
        self.model_combo = ttk.Combobox(settings_inner, textvariable=self.model_var, state="readonly")
        # cfg_frame alias kept for compatibility with any code referencing it
        self.cfg_frame = settings_inner

        # --- Settings dialog (hidden at startup) ---
        self._build_advanced_dialog()

        # --- State banner: colored strip below settings, changes with app state ---
        self._banner_frame = tk.Frame(self._header_frame, background=self.CLR_IDLE_BG, height=0)
        # Hidden initially — shown by _update_banner()
        self._banner_label = tk.Label(
            self._banner_frame, text="", font=self.FONT_VALUE,
            background=self.CLR_IDLE_BG, foreground=self.CLR_IDLE_FG,
            anchor="w", padx=12, pady=4,
        )
        self._banner_label.pack(fill="x")

        # --- Middle: file queue + run details ---
        self._paned = ttk.Panedwindow(root, orient="horizontal")
        self._paned.pack(fill="both", expand=True, pady=(6, 0))
        middle = self._paned
        # Apply the intended 60/40 idle split once real geometry exists —
        # without this the sash sat wherever clam left it (~80/20).
        self._panel_ratio_initialized = False
        self._user_panel_ratio: Optional[float] = None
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
        ttk.Label(left, text="Add files or folders to transcribe",
                  font=self.FONT_SMALL, foreground=C.TEXT_TERTIARY).pack(anchor="w", pady=(0, 8))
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

        # Reorder buttons live in the toolbar (right-aligned cluster) so the
        # tree's left edge aligns with the toolbar instead of an off-grid
        # floating gutter. Rightmost = move-bottom; visual order ⤒ ↑ ↓ ⤓.
        _mod = "⌥" if sys.platform == "darwin" else "Alt+"
        self._btn_move_bottom = self._make_button(toolbar, text="", command=self._move_selection_bottom, icon_name="move-bottom")
        self._btn_move_bottom.pack(side="right")
        ToolTip(self._btn_move_bottom, f"Move to bottom ({_mod}End)")
        self._btn_move_down = self._make_button(toolbar, text="", command=self._move_selection_down, icon_name="move-down")
        self._btn_move_down.pack(side="right", padx=(0, 2))
        ToolTip(self._btn_move_down, f"Move down ({_mod}Down)")
        self._btn_move_up = self._make_button(toolbar, text="", command=self._move_selection_up, icon_name="move-up")
        self._btn_move_up.pack(side="right", padx=(0, 2))
        ToolTip(self._btn_move_up, f"Move up ({_mod}Up)")
        self._btn_move_top = self._make_button(toolbar, text="", command=self._move_selection_top, icon_name="move-top")
        self._btn_move_top.pack(side="right", padx=(0, 2))
        ToolTip(self._btn_move_top, f"Move to top ({_mod}Home)")
        for btn in (self._btn_move_top, self._btn_move_up, self._btn_move_down, self._btn_move_bottom):
            self._set_button_enabled(btn, False)

        tree_container = ttk.Frame(files_frame)
        tree_container.pack(fill="both", expand=True)

        self.file_tree = ttk.Treeview(
            tree_container,
            columns=("length", "status", "transcript"),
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
        self.file_tree.tag_configure("queued", foreground=self.CLR_IDLE_FG)
        # The active row gets a subtle background so the eye finds it instantly
        self.file_tree.tag_configure("running", foreground=self.CLR_RUNNING_FG,
                                     background=C.HIGHLIGHT_HOVER)
        self.file_tree.tag_configure("done", foreground=self.CLR_SUCCESS_FG)
        self.file_tree.tag_configure("failed", foreground=self.CLR_ERROR_FG)
        self.file_tree.tag_configure("cancelled", foreground=self.CLR_WARNING_FG)
        # The row whose transcript is open, marked the way the running
        # row is: this is the file the pane is about.
        self.file_tree.tag_configure("reading",
                                     foreground=C.STATUS_RUNNING_FG,
                                     background=C.STATUS_RUNNING_BG)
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

        # Empty state: clear call-to-action when queue is empty
        self._empty_frame = tk.Frame(tree_container, background=C.BG_PRIMARY)
        self._empty_frame.grid(row=0, column=0, columnspan=3, sticky="nsew")
        self._empty_frame.lift()
        # Center the content vertically
        self._empty_frame.grid_rowconfigure(0, weight=1)
        self._empty_frame.grid_rowconfigure(2, weight=1)
        self._empty_frame.grid_columnconfigure(0, weight=1)
        empty_inner = tk.Frame(self._empty_frame, background=C.BG_PRIMARY)
        empty_inner.grid(row=1, column=0)
        tk.Label(
            empty_inner, text="\u266b", font=(SYSTEM_FONT, _fs(32)),
            foreground=C.TEXT_PLACEHOLDER, background=C.BG_PRIMARY,
        ).pack(pady=(0, 6))
        tk.Label(
            empty_inner, text="No audio files yet",
            font=(SYSTEM_FONT, _fs(12)), foreground=C.TEXT_SECONDARY, background=C.BG_PRIMARY,
        ).pack()
        # Filled in after _setup_dnd reports whether dropping actually works —
        # promising a gesture that silently does nothing is worse than silence.
        self._empty_dnd_hint = tk.Label(
            empty_inner, text="", font=(SYSTEM_FONT, _fs(9)),
            foreground=C.TEXT_PLACEHOLDER, background=C.BG_PRIMARY,
        )
        self._empty_dnd_hint.pack()
        # Small spacer before the Add files button
        tk.Frame(empty_inner, height=12, background=C.BG_PRIMARY).pack()
        self._empty_add_btn = self._make_button(
            empty_inner, text="  Add files\u2026  ",
            command=self.add_files, variant="primary",
            font=(SYSTEM_FONT, _fs(10), "bold"), icon_name="add-file-white",
        )
        self._empty_add_btn.pack()

        self._setup_dnd(tree_container)
        if getattr(self, "_dnd_enabled", False):
            self._empty_dnd_hint.configure(text="or drag and drop them here")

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
        ttk.Label(right, text="This run", font=self.FONT_SECTION).pack(anchor="w")
        self._run_subtitle = ttk.Label(right, text="",
                  font=self.FONT_SMALL, foreground=C.TEXT_TERTIARY)
        self._run_subtitle.pack(anchor="w", pady=(0, 8))
        details_frame = ttk.Frame(right, padding=(10, 0))
        details_frame.pack(fill="both", expand=True)

        # --- Result card: what the run produced, once it is over ---
        # Built before the plan card so it packs above it: the outcome
        # first, then what a further Start would do.
        self._result_card_edge = tk.Frame(details_frame,
                                          background=self.CLR_SUCCESS_FG)
        # NOT packed — shown by _show_result_card()
        result_box = tk.Frame(self._result_card_edge, background=C.BG_CARD,
                              highlightbackground=C.BORDER_CARD,
                              highlightthickness=1)
        result_box.pack(fill="both", padx=(_s(4), 0))
        result_inner = tk.Frame(result_box, background=C.BG_CARD,
                                padx=_s(14), pady=_s(12))
        result_inner.pack(fill="x")
        result_inner.grid_columnconfigure(0, weight=1)
        self._result_headline_var = tk.StringVar(value="")
        self._result_headline_label = tk.Label(
            result_inner, textvariable=self._result_headline_var,
            font=self.FONT_VALUE, background=C.BG_CARD,
            foreground=C.TEXT_PRIMARY, anchor="w", borderwidth=0, padx=0)
        self._result_headline_label.grid(row=0, column=0, sticky="w")
        self._result_detail_var = tk.StringVar(value="")
        tk.Label(result_inner, textvariable=self._result_detail_var,
                 font=self.FONT_SMALL, background=C.BG_CARD,
                 foreground=C.TEXT_SECONDARY, anchor="w", justify="left",
                 borderwidth=0, padx=0).grid(row=1, column=0, sticky="w",
                                             pady=(_s(2), 0))
        self._result_show_btn = self._make_button(
            result_inner, text="  Show them in the folder  ",
            command=self._show_run_outputs, variant="primary")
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
            strip_inner, text="Try it again", font=self.FONT_SMALL,
            background=C.STATUS_PAUSED_BG, foreground=C.STATUS_PAUSED_FG,
            cursor="hand2", borderwidth=0, padx=0)
        self._retry_link.pack(side="right")
        self._retry_link.bind("<Button-1>", lambda _e: self._retry_failed())

        # --- Plan card: what a Start would do, stated before it is pressed ---
        self._plan_card = tk.Frame(details_frame, background=C.BG_PRIMARY)
        self._plan_card.pack(fill="x")
        plan_box = tk.Frame(self._plan_card, background=C.BG_CARD,
                            highlightbackground=C.BORDER_CARD,
                            highlightthickness=1)
        plan_box.pack(fill="x")
        plan_inner = tk.Frame(plan_box, background=C.BG_CARD,
                              padx=_s(14), pady=_s(12))
        plan_inner.pack(fill="x")
        plan_inner.grid_columnconfigure(1, weight=1)
        # Every value is a chip: the row states the setting and opens the
        # alternatives. The phrase labels are kept so _refresh_plan_card can
        # restate a value without rebuilding the card.
        self._plan_value_labels: Dict[str, tk.Label] = {}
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
            self._plan_value_labels[key] = self._chip_labels[PLAN_CHIPS[key]]
        tk.Frame(plan_inner, height=1, background=C.BORDER_CARD).grid(
            row=len(rows), column=0, columnspan=2, sticky="ew",
            pady=(_s(11), _s(9)))
        self._plan_readiness_label = tk.Label(
            plan_inner, text="", font=self.FONT_SMALL, background=C.BG_CARD,
            foreground=self.CLR_SUCCESS_FG, anchor="w", justify="left",
            borderwidth=0, padx=0)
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
        rec_vsb = ttk.Scrollbar(rec_text_frame, orient="vertical", command=self._rec_text.yview)
        self._rec_text.configure(yscrollcommand=rec_vsb.set)
        self._rec_text.pack(side="left", fill="both", expand=True)
        rec_vsb.pack(side="right", fill="y")

        # Recording toolbar (copy, clear, save)
        rec_toolbar = tk.Frame(rec_inner, background=C.BG_PRIMARY)
        rec_toolbar.pack(fill="x", pady=(6, 0))
        self._make_button(rec_toolbar, text="Copy", command=self._copy_rec_text).pack(side="left", padx=(0, 6))
        self._make_button(rec_toolbar, text="Clear", command=self._clear_rec_text).pack(side="left", padx=(0, 6))
        self._make_button(rec_toolbar, text="Save to file", command=self._save_rec_text).pack(side="left")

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
                            highlightthickness=1)
        run_card.pack(fill="both", padx=(_s(4), 0))
        run_inner = tk.Frame(run_card, background=C.BG_CARD,
                             padx=_s(14), pady=_s(12))
        run_inner.pack(fill="x")

        self._run_pct_var = tk.StringVar(value="0%")
        self._run_pct_label = tk.Label(
            run_inner, textvariable=self._run_pct_var,
            font=(SYSTEM_FONT, _fs(30), "bold"), background=C.BG_CARD,
            foreground=self.CLR_RUNNING_ACCENT, anchor="w",
            borderwidth=0, padx=0)
        self._run_pct_label.pack(fill="x")

        # The bar: one track, or two even halves when the run is also
        # identifying speakers — left half finding them, right transcribing.
        self._run_bars = tk.Frame(run_inner, background=C.BG_CARD)
        self._run_bars.pack(fill="x", pady=(_s(10), 0))
        self._run_bars.grid_columnconfigure(0, weight=1, uniform="bar")
        self._run_bars.grid_columnconfigure(1, weight=1, uniform="bar")
        self._speaker_bar_column = tk.Frame(self._run_bars,
                                            background=C.BG_CARD)
        self._speaker_progress = ttk.Progressbar(self._speaker_bar_column,
                                                 mode="determinate")
        self._speaker_progress.pack(fill="x")
        tk.Label(self._speaker_bar_column, text="Speakers",
                 font=self.FONT_SMALL, background=C.BG_CARD,
                 foreground=C.TEXT_TERTIARY, anchor="w",
                 borderwidth=0, padx=0).pack(fill="x", pady=(_s(3), 0))
        self._transcribe_bar_column = tk.Frame(self._run_bars,
                                               background=C.BG_CARD)
        self.current_progress = ttk.Progressbar(self._transcribe_bar_column,
                                                mode="determinate")
        self.current_progress.pack(fill="x")
        tk.Label(self._transcribe_bar_column, text="Transcribing",
                 font=self.FONT_SMALL, background=C.BG_CARD,
                 foreground=C.TEXT_TERTIARY, anchor="w",
                 borderwidth=0, padx=0).pack(fill="x", pady=(_s(3), 0))
        self._set_run_bar_split(False)

        # How long is left, and the way in to the run's own totals.
        info_row = tk.Frame(run_inner, background=C.BG_CARD)
        info_row.pack(fill="x", pady=(_s(12), 0))
        self._run_time_left_var = tk.StringVar(value="")
        tk.Label(info_row, textvariable=self._run_time_left_var,
                 font=self.FONT_SMALL, background=C.BG_CARD,
                 foreground=C.TEXT_SECONDARY, anchor="w",
                 borderwidth=0, padx=0).pack(side="left")
        self._run_details_open = False
        self._run_details_link = tk.Label(
            info_row, text="Details ▾", font=self.FONT_SMALL,
            background=C.BG_CARD, foreground=self.CLR_RUNNING_ACCENT,
            cursor="hand2", borderwidth=0, padx=0)
        self._run_details_link.pack(side="right")
        self._run_details_link.bind("<Button-1>",
                                    lambda _e: self._toggle_run_details())

        self._run_details_panel = tk.Frame(run_inner, background=C.BG_CARD)
        # NOT packed — opened by Details
        self._run_details_var = tk.StringVar(value="")
        tk.Label(self._run_details_panel, textvariable=self._run_details_var,
                 font=self.FONT_SMALL, background=C.BG_CARD,
                 foreground=C.TEXT_SECONDARY, anchor="w", justify="left",
                 borderwidth=0, padx=0).pack(fill="x")
        # Feeds the taskbar; the run's own totals read as sentences above.
        self.overall_progress = ttk.Progressbar(self._run_details_panel,
                                                mode="determinate")

        # The controls that act on the run, in the card that describes it.
        self._run_footer = tk.Frame(run_inner, background=C.BG_CARD)
        self._run_footer.pack(fill="x", pady=(_s(13), 0))
        self._run_controls = ttk.Frame(self._run_footer)
        # NOT packed initially — shown by _show_run_controls()
        self.pause_button = self._make_button(
            self._run_controls, text="Pause", command=self.pause_processing)
        self.pause_button.pack(side="left")
        self.resume_button = self._make_button(
            self._run_controls, text="Resume", command=self.resume_processing)
        self.resume_button.pack(side="left", padx=(_s(6), 0))
        self.stop_button = self._make_button(
            self._run_controls, text="Stop after this file",
            command=self.request_stop_after_current)
        self.stop_button.pack(side="left", padx=(_s(6), 0))
        self.cancel_button = self._make_button(
            self._run_footer, text="Cancel", command=self.request_cancel_now,
            variant="destructive")
        # NOT packed initially — shown alongside _run_controls when running

        # Tabbed panel: Preview / Log (inside run details, shown on first run)
        self._detail_notebook = ttk.Notebook(self._run_details_frame)
        self._detail_notebook.pack(fill="both", expand=True)

        preview_tab = ttk.Frame(self._detail_notebook, padding=4)
        self._detail_notebook.add(preview_tab, text="Live preview")
        # Preview toolbar with copy button
        preview_toolbar = ttk.Frame(preview_tab)
        preview_toolbar.pack(fill="x", pady=(0, 4))
        self._copy_preview_btn = self._make_button(
            preview_toolbar, text="Copy to clipboard", command=self._copy_preview_text)
        self._copy_preview_btn.pack(side="right")
        self._transcript_header_var = tk.StringVar(value="")
        self._transcript_header = tk.Label(
            preview_tab, textvariable=self._transcript_header_var,
            font=self.FONT_LABEL, background=C.BG_ELEVATED,
            foreground=C.TEXT_PRIMARY, anchor="w",
            padx=self._s(12), pady=self._s(7))
        # NOT packed — shown while the panel holds one file's transcript
        preview_container = ttk.Frame(preview_tab)
        preview_container.pack(fill="both", expand=True)
        self.preview_text = tk.Text(
            preview_container, height=14, wrap="word",
            font=(SYSTEM_FONT, _fs(11)),
            background=C.BG_ELEVATED, foreground=C.TEXT_PRIMARY,
            insertbackground=C.TEXT_PRIMARY,
            relief="flat", borderwidth=0,
            highlightthickness=1, highlightbackground=C.BORDER_CARD,
            highlightcolor=C.BORDER_CARD,
            padx=self._s(12), pady=self._s(8),
            spacing1=self._s(1), spacing3=self._s(4),
        )
        # RTL/LTR tag for Hebrew vs other languages
        self.preview_text.tag_configure("rtl", justify="right")
        self.preview_text.tag_configure("ltr", justify="left")
        preview_vsb = ttk.Scrollbar(preview_container, orient="vertical", command=self.preview_text.yview)
        self.preview_text.configure(yscrollcommand=preview_vsb.set)
        self.preview_text.pack(side="left", fill="both", expand=True)
        preview_vsb.pack(side="right", fill="y")

        log_tab = ttk.Frame(self._detail_notebook, padding=4)
        self._detail_notebook.add(log_tab, text="Log")

        # --- Log view toggle toolbar ---
        log_toolbar = ttk.Frame(log_tab)
        log_toolbar.pack(fill="x", pady=(0, 4))
        self._log_activity_btn = self._make_button(
            log_toolbar, text="Activity",
            command=lambda: self._switch_log_view("activity"))
        self._log_activity_btn.pack(side="left", padx=(0, 2))
        self._log_raw_btn = self._make_button(
            log_toolbar, text="Raw",
            command=lambda: self._switch_log_view("raw"))
        self._log_raw_btn.pack(side="left")

        # --- Activity view (structured Treeview) ---
        self._log_activity_frame = ttk.Frame(log_tab)
        self._activity_tree = ttk.Treeview(
            self._log_activity_frame,
            columns=("wall_time", "timestamp"),
            show="tree",  # show tree column only (no headings)
            selectmode="browse",
        )
        self._activity_tree.column("#0", width=self._s(520), stretch=True)
        self._activity_tree.column("wall_time", width=self._s(60), anchor="e", stretch=False)
        self._activity_tree.column("timestamp", width=self._s(60), anchor="e", stretch=False)

        # Tag styles for activity tree nodes
        self._activity_tree.tag_configure("group_setup", foreground=C.LOG_GROUP_FG,
                                          font=(SYSTEM_FONT, _fs(10), "bold"))
        self._activity_tree.tag_configure("group_files", foreground=C.TEXT_PRIMARY,
                                          font=(SYSTEM_FONT, _fs(10), "bold"))
        self._activity_tree.tag_configure("file_ok", foreground=C.STATUS_SUCCESS_FG)
        self._activity_tree.tag_configure("file_fail", foreground=C.LOG_ERROR_FG)
        self._activity_tree.tag_configure("file_warn", foreground=C.STATUS_WARNING_FG)
        self._activity_tree.tag_configure("file_running", foreground=C.STATUS_RUNNING_FG)
        self._activity_tree.tag_configure("results", foreground=C.LOG_GROUP_FG,
                                          font=(SYSTEM_FONT, _fs(10), "italic"))
        self._activity_tree.tag_configure("detail", foreground=C.TEXT_TERTIARY)
        self._activity_tree.tag_configure("error_detail", foreground=C.LOG_ERROR_FG)
        self._activity_tree.tag_configure("user_action", foreground=C.TEXT_TERTIARY)

        activity_vsb = ttk.Scrollbar(self._log_activity_frame, orient="vertical",
                                     command=self._activity_tree.yview)
        self._activity_tree.configure(yscrollcommand=activity_vsb.set)
        self._activity_tree.pack(side="left", fill="both", expand=True)
        activity_vsb.pack(side="right", fill="y")

        # --- Raw view (existing tk.Text) ---
        self._log_raw_frame = ttk.Frame(log_tab)
        # Deliberate monospace for the raw log (matches the crash dialog);
        # the defect was the implicit TkFixedFont fallback and zero padding.
        self.log_text = tk.Text(
            self._log_raw_frame, height=14, wrap="word",
            font=("Consolas" if sys.platform == "win32" else "Menlo", _fs(9)),
            background=C.BG_ELEVATED, foreground=C.TEXT_PRIMARY,
            relief="flat", borderwidth=0,
            highlightthickness=1, highlightbackground=C.BORDER_CARD,
            highlightcolor=C.BORDER_CARD,
            padx=self._s(10), pady=self._s(8),
        )
        # Color-coded log tags
        self.log_text.tag_configure("info", foreground=C.TEXT_PRIMARY)
        self.log_text.tag_configure("warning", foreground=C.STATUS_WARNING_FG)
        self.log_text.tag_configure("error", foreground=C.LOG_ERROR_FG)
        log_vsb = ttk.Scrollbar(self._log_raw_frame, orient="vertical",
                                command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_vsb.set)
        self.log_text.pack(side="left", fill="both", expand=True)
        log_vsb.pack(side="right", fill="y")

        # Activity tree context menu
        self._activity_menu = tk.Menu(self._activity_tree, tearoff=0)
        self._activity_menu.add_command(label="Expand all",
                                        command=self._activity_expand_all)
        self._activity_menu.add_command(label="Collapse all",
                                        command=self._activity_collapse_all)
        self._activity_menu.add_separator()
        self._activity_menu.add_command(label="Copy all to clipboard",
                                        command=self._activity_copy_all)
        self._activity_tree.bind("<Button-3>" if sys.platform != "darwin" else "<Button-2>",
                                 self._activity_show_context_menu)

        # Default to Activity view
        self._switch_log_view("activity")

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
        self.destroy()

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

        Each reads the tk var the Settings dialog drives, so the card and the
        dialog can only agree; the words themselves come from the presenter.
        """
        formats = [f for f, var in self.format_vars.items() if var.get()]
        out_dir = self.output_dir_var.get().strip()
        language = self.language_var.get()
        return [
            ("Language", LANGUAGE_DISPLAY.get(language, language)),
            ("Accuracy", presenter.accuracy_row(self.speed_preset_var.get())),
            ("Speakers", presenter.speakers_row(bool(self.diarize_var.get()))),
            ("Save as", presenter.formats_row(formats)),
            ("Save to", presenter.save_to_row(
                Path(out_dir).name if out_dir else "",
                self._output_is_beside_audio())),
        ]

    def _plan_readiness_line(self) -> str:
        """Whether the model this language needs is already on the computer."""
        language = self.language_var.get()
        language = LANGUAGE_DISPLAY.get(language, language)
        label = self.model_var.get()
        if not label:
            return f"No model is available for {language} yet."
        _friendly, _lang_tag, size = parse_model_label(label)
        return presenter.readiness_line(language, "[hub]" not in label, size)

    def _plan_subtitle(self) -> str:
        """The line above the plan card: what a Start would take on.

        The total is marked "+" while any file's length is still being
        probed, the same way the queue summary marks it.
        """
        known = [self.file_durations[p] for p in self.file_paths
                 if self.file_durations.get(p)]
        audio = None
        if known:
            audio = format_hms(sum(known))
            if len(known) != len(self.file_paths):
                audio += "+"
        return presenter.plan_subtitle(len(self.file_paths), audio)

    def _update_model_info_line(self) -> None:
        """Keep the main-window model line in step with the resolved model."""
        if not hasattr(self, "_model_info_var"):
            return
        label = self.model_var.get()
        if not label:
            self._model_info_var.set("Model: none available for this language")
            return
        friendly, _lang_tag, size_str = parse_model_label(label)
        parts = [f"Model: {friendly}"]
        if size_str:
            parts.append(size_str)
        parts.append("downloads on first use" if "[hub]" in label else "ready")
        self._model_info_var.set(" \u00b7 ".join(parts))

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
            if "[hub]" not in label:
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
        dlg.title("Download the transcription model?")
        dlg.resizable(False, False)
        dlg.transient(self)
        dlg.grab_set()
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
        self.wait_window(dlg)

        if outcome["action"] == "cancel":
            return False
        if outcome["action"] == "download_and_remove":
            self._remove_superseded(superseded)
        return True

    def _language_tooltip_text(self) -> str:
        """Build dynamic tooltip text for the language combobox.

        Shows the auto-selected model, its size, download status,
        language optimization info, and the transcription engine.
        """
        label = self.model_var.get()
        if not label:
            return "No model available for this language."
        friendly, lang_tag, size_str = parse_model_label(label)

        # Line 1: model name + size
        model_line = friendly
        if size_str:
            model_line += f" ({size_str}"
            if "[hub]" in label:
                model_line += ", downloads on first use"
            else:
                model_line += ", cached"
            model_line += ")"
        elif "[hub]" in label:
            model_line += " (downloads on first use)"

        # Line 2: language affinity
        if lang_tag == "Hebrew":
            affinity = "Hebrew-optimized model"
        elif lang_tag == "English":
            affinity = "English-optimized model"
        elif lang_tag == "Multilingual":
            lang_display = self._lang_display_var.get()
            affinity = f"Multilingual model (supports {lang_display})"
        else:
            affinity = lang_tag

        # Line 3: engine
        backend = self.backend_var.get() if hasattr(self, "backend_var") else ""
        engine = "faster-whisper" if "faster" in backend else backend if backend else ""

        parts = [f"Model: {model_line}", affinity]
        if engine:
            parts.append(f"Engine: {engine}")
        return "\n".join(parts)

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
        """Centre a modal on the main window, clamped to the screen.

        A modal holds a grab, so one that landed fully off-screen would look
        like a frozen app. min before max so the top-left corner wins when
        both bounds conflict.
        """
        dlg.update_idletasks()
        x = self.winfo_x() + (self.winfo_width() - dlg.winfo_width()) // 2
        y = self.winfo_y() + (self.winfo_height() - dlg.winfo_height()) // 2
        x = max(0, min(x, self.winfo_screenwidth() - dlg.winfo_width()))
        y = max(0, min(y, self.winfo_screenheight() - dlg.winfo_height()))
        dlg.geometry(f"+{x}+{y}")
        dlg.focus_set()

    def _reset_preview(self) -> None:
        """Clear the preview pane and the paragraph state that tracks it.

        Only the pane: each file's own lines are kept, so a finished row can
        still open its text after the run has moved on.
        """
        self.preview_text.delete("1.0", "end")
        self._preview_has_content = False
        self._preview_labeled = False
        self._reading_path = None
        self._show_transcript_header(None)

    def _set_preview_placeholder(self, message: str) -> None:
        """Show a status line in the preview pane while it holds no transcript.

        Never overwrites real transcript text — once a segment has arrived the
        pane belongs to the file being transcribed.
        """
        if self._preview_has_content:
            return
        self.preview_text.delete("1.0", "end")
        self.preview_text.insert("end", message + "\n", "ltr")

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
        if not self._preview_has_content:
            # The pane holds a status line or nothing; either way it is ours.
            self.preview_text.delete("1.0", "end")

        tag = self._get_preview_text_tag()
        rtl = tag == "rtl"

        lines = []
        if new_turn:
            if self._preview_has_content and (speaker_label
                                              or self._preview_labeled):
                lines.append("\n")
            if speaker_label:
                lines.append(
                    self._bidi_display(f"{speaker_label}:", rtl) + "\n")
            self._preview_labeled = bool(speaker_label)
        lines.append(self._bidi_display(text, rtl) + "\n")

        for line in lines:
            self.preview_text.insert("end", line, tag)
        self.preview_text.see("end")
        self._preview_has_content = True
        self._remember_preview(lines, tag)

    def _remember_preview(self, lines: List[str], tag: str) -> None:
        """Keep this file's transcript as the lines it was rendered from.

        Stored, never re-derived: opening the file again inserts each line
        once, the same way it arrived.
        """
        path_str = self._current_file_path
        if not path_str:
            return
        kept = self.file_previews.setdefault(path_str, [])
        kept.extend((line, tag) for line in lines)

    def _show_transcript_header(self, path_str: Optional[str]) -> None:
        """Name the file whose transcript the panel is showing.

        Nothing while the panel holds the run's live stream: that text is
        about the file the run card already names.
        """
        if not path_str:
            self._transcript_header_var.set("")
            if self._transcript_header.winfo_manager():
                self._transcript_header.pack_forget()
            return
        length = format_hms(self.file_durations.get(path_str))
        name = bidi_name(Path(path_str).name)
        self._transcript_header_var.set(f"{name}   {length}")
        if not self._transcript_header.winfo_manager():
            self._transcript_header.pack(fill="x", side="top",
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
        self._reading_path = path_str
        self.preview_text.delete("1.0", "end")
        for line, tag in kept:
            self.preview_text.insert("end", line, tag)
        self.preview_text.see("1.0")
        self._preview_has_content = True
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
        ToolTip(self.language_combo, self._language_tooltip_text)
        if self.diarize_check is not None:
            ToolTip(self.diarize_check,
                    "Label each line with the speaker. Labels follow the\n"
                    "transcript language (\u05d3\u05d5\u05d1\u05e8 1 for Hebrew, Speaker 1 otherwise).\n"
                    "Runs before transcription, so each file takes longer.")
        if getattr(self, "diarize_device_combo", None) is not None:
            ToolTip(self.diarize_device_combo,
                    "Auto uses Apple Silicon GPU acceleration (MPS) when\n"
                    "available. Choose CPU on machines with 8 GB RAM.")
        ToolTip(self._keep_awake_check,
                "Prevent the computer from sleeping during transcription.\n"
                "Recommended for long batches that run unattended.")
        ToolTip(self._adv_btn, "Open settings: speed, output files,\ntranslation, speakers, troubleshooting")
        ToolTip(self._btn_clear,
                "Clear the file list and reset this session's\nactivity log and statistics")
        ToolTip(self.start_button, "Start transcription  (Ctrl+Enter)")
        ToolTip(self.pause_button, "Pause at the next safe point")
        ToolTip(self.resume_button, "Resume transcription")
        ToolTip(self.stop_button, "Finish the current file, then stop")
        ToolTip(self.cancel_button, "Cancel immediately  (Escape)")

    def _build_advanced_dialog(self) -> None:
        """Create the Settings dialog.

        The everyday choices read as two sentences that state what will
        happen; each underlined phrase opens a small menu of the
        alternatives, described in plain words, with a recommended choice
        marked where the menu has one. The technical controls live in two
        sections that open on demand.
        """
        _s = self._s
        self._adv_dialog = tk.Toplevel(self)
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
        self._adv_dialog.withdraw()
        self._adv_dialog.configure(background=C.BG_PRIMARY)

        # --- Header ---
        header = tk.Frame(self._adv_dialog, background=C.BG_PRIMARY)
        header.pack(fill="x", padx=_s(20), pady=(_s(14), 0))
        ttk.Label(header, text="Settings", font=self.FONT_SECTION).pack(anchor="w")
        ttk.Label(header,
                  text="Click any underlined phrase to change it.",
                  font=self.FONT_SMALL, foreground=C.TEXT_TERTIARY).pack(
            anchor="w", pady=(0, _s(4)))

        # --- Footer, packed before the body so OK and Reset keep their row
        # however tall the column grows ---
        footer = tk.Frame(self._adv_dialog, background=C.BG_PRIMARY)
        footer.pack(side="bottom", fill="x", padx=_s(20), pady=(_s(10), _s(16)))
        tk.Frame(self._adv_dialog, background=C.BORDER_LIGHT, height=1).pack(
            side="bottom", fill="x", padx=_s(20))

        self._reset_btn = self._make_button(
            footer, text="Reset to recommended",
            command=self._reset_to_recommended)
        self._reset_btn.pack(side="left")
        # The engine and the live-recording opt-in are deliberately outside
        # this button's reach, so the tooltip names what it does cover.
        ToolTip(self._reset_btn,
                "Return the transcription choices in this window to the\n"
                "values HebrewScribe ships with.")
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

        def hint(parent, text: str, indent: int = 0, pady=(0, 0)):
            lbl = tk.Label(parent, text=text, font=self.FONT_SMALL,
                           background=C.BG_PRIMARY, foreground=C.TEXT_TERTIARY,
                           justify="left", anchor="w", wraplength=wrap - indent,
                           borderwidth=0, padx=0)
            lbl.pack(anchor="w", padx=(indent, 0), pady=pady)
            return lbl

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

        # ── The sentences ──
        # The everyday layer is two sentences; each underlined phrase is a
        # chip whose menu offers the alternatives. The frames are rendered
        # by _update_sentence_settings, which the var traces below keep
        # current.
        self._sentence1_frame = tk.Frame(body, background=C.BG_PRIMARY)
        self._sentence1_frame.pack(anchor="w", fill="x", pady=(_s(10), 0))
        self._sentence2_frame = tk.Frame(body, background=C.BG_PRIMARY)
        self._sentence2_frame.pack(anchor="w", fill="x", pady=(_s(6), 0))

        # ── Fine-tune (collapsed) ──
        self._adv_sections = {}
        ft_panel = collapsed_header(
            "finetune", "Fine-tune (advanced)",
            "beam size, batch size, silence skipping, sentence context",
            top=_s(22))
        ft_inner = tk.Frame(ft_panel, background=C.BG_PRIMARY)
        ft_inner.pack(fill="x", padx=(_s(16), 0), pady=(_s(4), _s(2)))
        hint(ft_inner, "Changing these makes the sentence above read "
                       "“with custom fine-tune settings”. "
                       "“Reset to recommended” undoes it.",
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

        # ── Troubleshooting & storage (collapsed) ──
        ts_preview = ("computer check, engine, device, precision, "
                      "downloaded models")
        if sys.platform == "darwin":
            ts_preview = ("computer check, engine, device, precision, "
                          "speaker ID, downloaded models")
        ts_panel = collapsed_header(
            "trouble", "Troubleshooting & storage", ts_preview, top=_s(8))
        ts_inner = tk.Frame(ts_panel, background=C.BG_PRIMARY)
        ts_inner.pack(fill="x", padx=(_s(16), 0), pady=(_s(4), 0))
        hint(ts_inner, "Only needed when something isn’t working. Every "
                       "setting here has a safe automatic choice.",
             pady=(0, _s(6)))

        st_row = tk.Frame(ts_inner, background=C.BG_PRIMARY)
        st_row.pack(fill="x")
        tk.Label(st_row, text="Check this computer", font=self.FONT_LABEL,
                 background=C.BG_PRIMARY, foreground=C.TEXT_PRIMARY,
                 width=18, anchor="w", borderwidth=0, padx=0).pack(side="left")
        self._selftest_btn = self._make_button(
            st_row, text="▶ Run check", command=self._run_selftest,
            font=self.FONT_SMALL, padx=8, pady=4)
        self._selftest_btn.pack(side="left")
        self._selftest_status = tk.Label(
            st_row, text="", font=self.FONT_SMALL,
            background=C.BG_PRIMARY, foreground=C.TEXT_TERTIARY,
            borderwidth=0, padx=0)
        self._selftest_status.pack(side="left", padx=(_s(8), 0))
        hint(ts_inner, "Verifies that transcription works on this computer.",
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
                                lambda e: self.refresh_models())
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
                           "is right for this Mac.", pady=(0, _s(6)))
        else:
            # Non-mac platforms have no device choice: the worker's "auto"
            # resolves to CUDA-if-available, else CPU.
            self.diarize_device_combo = None

        md_row = tk.Frame(ts_inner, background=C.BG_PRIMARY)
        md_row.pack(fill="x")
        tk.Label(md_row, text="Downloaded models", font=self.FONT_LABEL,
                 background=C.BG_PRIMARY, foreground=C.TEXT_PRIMARY,
                 width=18, anchor="w", borderwidth=0, padx=0).pack(side="left")
        self._open_model_dir_btn = self._make_button(
            md_row, text="Open model folder",
            command=self._open_model_cache_dir,
            font=self.FONT_SMALL, padx=8, pady=4)
        self._open_model_dir_btn.pack(side="left")
        self._update_model_dir_button_state()
        ToolTip(self._open_model_dir_btn,
                "Open the folder where downloaded transcription models are stored.\n"
                "You can delete models here to free disk space.")
        hint(ts_inner, "Language models are stored on this computer. Delete "
                       "old ones there to free disk space.",
             pady=(0, _s(4)))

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

        # The sentences follow every choice they name — a manual fine-tune
        # edit flips the preset var to "custom" through its traces, and the
        # first phrase rewords itself. Seeded right after registering: the
        # vars already hold the saved choices, and the trace alone would
        # never fire for them.
        for var in (self.speed_preset_var, self.task_var,
                    self.num_speakers_var, self.overwrite_outputs_var,
                    *self.format_vars.values()):
            var.trace_add("write",
                          lambda *_: self._update_sentence_settings())
        self._update_sentence_settings()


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

    def _update_sentence_settings(self) -> None:
        """Recompose both sentences (a no-op until the dialog builds — the
        traced vars exist before the widgets do)."""
        if not hasattr(self, "_sentence1_frame"):
            return
        self._render_sentence(self._sentence1_frame,
                              self._sentence1_segments())
        self._render_sentence(self._sentence2_frame,
                              self._sentence2_segments())

    def _render_sentence(self, container: tk.Frame, segments: list) -> None:
        """Lay one sentence out as flowed rows of labels.

        A chip never breaks internally and punctuation right after a chip
        stays glued to it, so lines break only between words. The wrap
        width is fixed, which keeps the flow independent of when the
        dialog is mapped.
        """
        _s = self._s
        for child in container.winfo_children():
            child.destroy()
        # Tokens: [chip-key or None, text, glued trailing punctuation].
        tokens: list = []
        for text, chip in segments:
            if chip is not None:
                tokens.append([chip, text, ""])
                continue
            for word in text.split():
                if word[0] in ",.;:" and tokens:
                    tokens[-1][2] += word
                else:
                    tokens.append([None, word, ""])
        body_font = tkfont.Font(font=self.FONT_SENTENCE)
        chip_font = tkfont.Font(font=self.FONT_SENTENCE_CHIP)
        space = body_font.measure(" ")
        max_w = _s(520)
        row = None
        row_w = 0
        for chip, text, suffix in tokens:
            if chip is None:
                width = body_font.measure(text + suffix)
            else:
                width = (chip_font.measure(text) + _s(3) + _s(8)
                         + body_font.measure(suffix))
            if row is None or (row_w and row_w + width > max_w):
                row = tk.Frame(container, background=C.BG_PRIMARY)
                row.pack(anchor="w", pady=(0, _s(5)))
                row_w = 0
            self._render_sentence_token(row, chip, text, suffix, space)
            row_w += width + space

    def _render_sentence_token(self, row: tk.Frame, chip: Optional[str],
                               text: str, suffix: str, space: int) -> None:
        """One word or one chip, with the chip's underline and chevron."""
        _s = self._s
        tok = tk.Frame(row, background=C.BG_PRIMARY)
        tok.pack(side="left", padx=(0, space))
        if chip is None:
            tk.Label(tok, text=text + suffix, font=self.FONT_SENTENCE,
                     background=C.BG_PRIMARY, foreground=C.TEXT_PRIMARY,
                     borderwidth=0, padx=0, pady=0).grid(
                row=0, column=0, sticky="w")
            # A transparent bar mirrors the chip underline, so every token
            # is the same height and the row's centering keeps baselines
            # level.
            tk.Frame(tok, background=C.BG_PRIMARY, height=_s(2)).grid(
                row=1, column=0, sticky="ew")
            return
        self._fill_chip(tok, chip, text, font=self.FONT_SENTENCE_CHIP,
                        background=C.BG_PRIMARY)
        if suffix:
            tk.Label(tok, text=suffix, font=self.FONT_SENTENCE,
                     background=C.BG_PRIMARY, foreground=C.TEXT_PRIMARY,
                     borderwidth=0, padx=0, pady=0).grid(
                row=0, column=2, sticky="w")

    def _make_chip(self, parent: tk.Frame, key: str, text: str, *,
                   font, background: str) -> tk.Frame:
        """A chip of its own, for a caller that is not building a sentence."""
        tok = tk.Frame(parent, background=background)
        self._fill_chip(tok, key, text, font=font, background=background)
        return tok

    def _fill_chip(self, tok: tk.Frame, key: str, text: str, *,
                   font, background: str) -> None:
        """Lay one chip into *tok*: its phrase, a chevron and the underline.

        The phrase label is kept in ``_chip_labels`` so a caller that only
        restates the value can rewrite it without rebuilding the chip.
        """
        _s = self._s
        phrase = tk.Label(tok, text=text, font=font,
                          background=background,
                          foreground=C.ACCENT_PRESS, cursor="hand2",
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
            fill=C.ACCENT_PRESS, outline="")
        chevron.grid(row=0, column=1, padx=(_s(3), 0))
        underline = tk.Frame(tok, background=C.CHIP_UNDERLINE, height=_s(2),
                             cursor="hand2")
        underline.grid(row=1, column=0, columnspan=2, sticky="ew")
        self._chip_widgets[key] = tok
        self._chip_labels[key] = phrase

        def hover(on: bool) -> None:
            fg = C.ACCENT if on else C.ACCENT_PRESS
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
        # A run has the plan's settings in hand, so its chips do not open.
        if getattr(self, "_run_locked", False) and key in PLAN_CHIPS.values():
            return
        anchor = self._chip_widgets.get(key)
        if anchor is None:
            return
        self._build_chip_menu(key, anchor)

    def _new_chip_menu(self, anchor: tk.Widget) -> tk.Toplevel:
        """The popup window, owned by the window the chip is in.

        Chips appear in the main window and in the Settings dialog, so the
        owner comes from the anchor: a popup owned by a window that is not on
        screen is not guaranteed to map.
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
        """One chip menu's rows: (label, trade-off, badge, ticked, action).

        Both surfaces that carry chips — the settings sentence and the plan
        card — build their menus here, so a row can only offer what the chip
        beside it states. A key with no table offers nothing rather than
        raising: an unbuilt chip must never take a window down.
        """
        rows: list = []

        def offer(table, current, action) -> None:
            for value, label, desc, rec in table:
                rows.append((label, desc, rec, value == current,
                             lambda v=value: self._pick_from_menu(action, v)))

        if key == "accuracy":
            offer(self._ACCURACY_MENU, self.speed_preset_var.get(),
                  self._select_speed_preset)
        elif key == "plan_accuracy":
            offer(tuple((value, presenter.accuracy_row(value), desc, rec)
                        for value, _label, desc, rec in self._ACCURACY_MENU),
                  self.speed_preset_var.get(), self._select_speed_preset)
        elif key == "plan_language":
            offer(self._LANGUAGE_MENU, self.language_var.get(),
                  self._choose_language)
        elif key == "plan_speakers":
            # Without the speaker engine there is nothing to arm, so the menu
            # offers only the run that can actually happen.
            table = self._SPEAKER_LABELS_MENU if _HAS_PYANNOTE \
                else self._SPEAKER_LABELS_MENU[:1]
            offer(table, bool(self.diarize_var.get()),
                  self._choose_speaker_labels)
        elif key in ("formats", "plan_formats"):
            for value, label, desc in self._FORMATS_MENU:
                rows.append((label, desc, False,
                             bool(self.format_vars[value].get()),
                             lambda v=value:
                             self._toggle_format_from_menu(v)))
        elif key == "translation":
            offer(self._TRANSLATION_MENU, self.task_var.get(),
                  self._choose_translation)
        elif key == "speakers":
            # A count this menu does not list leaves every row unticked
            # rather than ticking "Automatic": the sentence beside it says
            # the real number, and the menu must not contradict it.
            offer(self._SPEAKERS_MENU,
                  str(self.num_speakers_var.get()).strip(),
                  self._choose_speakers)
        elif key == "overwrite":
            offer(self._OVERWRITE_MENU, bool(self.overwrite_outputs_var.get()),
                  self._choose_overwrite)
        elif key == "plan_save_to":
            # Actions rather than values: a folder is picked in a chooser,
            # and this is the way to the one already chosen. The row names
            # the whole path, which the chip has only room to end with.
            folder = self.output_dir_var.get().strip()
            rows.append(("Choose another folder…" if folder
                         else "Choose a folder…", "", False, False,
                         lambda: self._run_from_menu(self.choose_output_dir)))
            if folder:
                rows.append(("Open this folder", folder, False, False,
                             lambda: self._run_from_menu(
                                 self.open_output_folder)))
        return rows

    def _fill_chip_menu(self, inner: tk.Frame, key: str) -> None:
        """Build one chip menu's rows from its table."""
        _s = self._s
        tk.Frame(inner, width=_s(330), height=1,
                 background=C.BG_ELEVATED).pack()
        rows = self._chip_menu_rows(key)
        for index, spec in enumerate(rows):
            if index:
                tk.Frame(inner, background=C.MENU_SEPARATOR, height=1).pack(
                    fill="x")
            self._chip_menu_row(inner, *spec)
        if key in ("speakers", "plan_speakers") and not _HAS_PYANNOTE:
            tk.Frame(inner, background=C.MENU_SEPARATOR, height=1).pack(
                fill="x")
            tk.Label(inner, text=self._install_hint(
                         'pip install -e ".[diarization]" from the '
                         'project root'),
                     font=self.FONT_SMALL, background=C.BG_ELEVATED,
                     foreground=C.TEXT_TERTIARY, justify="left", anchor="w",
                     wraplength=_s(300)).pack(
                fill="x", padx=_s(10), pady=_s(6))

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
        """Return the transcription choices here to a fresh install's values.

        Three controls stay where the user put them. Live recording is a
        feature opt-in rather than a quality setting; the transcription
        engine describes what is installed on this machine; and the main
        window, not this one, owns language and output folder.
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
        self.num_speakers_var.set(str(d["last_num_speakers"]))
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
        """Show the Settings dialog sized to its content, centered on parent."""
        # Settings are snapshotted into RunOptions when a run starts, so edits
        # made during one are silently discarded. Say so instead of accepting
        # them; the same rule the queue controls follow.
        if self._run_active():
            self._notify_run_busy(
                "the settings can't be changed — this run already "
                "has its settings.")
            return
        # Dictation holds the microphone and a loaded model of its own, and
        # the engine and device choices in here are read when it starts.
        if self._recording_active():
            self._notify_recording_busy("the settings can't be changed.")
            return
        # A model may have been downloaded since the dialog was built.
        self._update_model_dir_button_state()
        self._adv_dialog.deiconify()
        self._size_advanced_dialog(recenter=True)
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
                self.status_text = str(payload.get("step") or "")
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
                  self.compute_type_var.get()))
        self._selftest_thread.start()
        self._poll_selftest()

    def _selftest_worker(self, backend: str, device: str,
                         compute_type: str) -> None:
        """Background thread: run the self-test and store the result."""
        self._selftest_result: Optional[SelfTestResult] = None
        self._selftest_result = run_selftest(
            self._selftest_host,
            backend=backend,
            device=device,
            compute_type=compute_type,
        )

    def _poll_selftest(self) -> None:
        """Poll for self-test progress and completion from the main thread."""
        if self._selftest_thread and self._selftest_thread.is_alive():
            host = getattr(self, "_selftest_host", None)
            step = getattr(host, "status_text", "") if host is not None else ""
            if step:
                self._selftest_status.configure(text=step,
                                                foreground=C.TEXT_TERTIARY)
            self.after(200, self._poll_selftest)
            return
        # Done — restore button
        self._selftest_btn.configure(state="normal", text="\u25b6 Run check")
        result = getattr(self, "_selftest_result", None)
        if result is None:
            self._selftest_status.configure(text="Error", foreground=C.LOG_FAIL_FG)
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
            if total > 50 and abs(self._paned.sashpos(0) - int(total * 0.55)) <= self._s(24):
                self._paned.sashpos(0, prev)
                self._reposition_grip()
        except Exception:
            pass

    def _show_result_card(self, done: int, failed_paths: List[str],
                          ended_early: bool) -> None:
        """Put the run's outcome where the run card was.

        The plan card follows it, so a further Start is beside the plan it
        would run; the amber strip appears only when a file did not work.
        """
        not_started = self._count_by_status()[QUEUED]
        rows = dict(self._plan_row_values())
        self._result_headline_var.set(
            presenter.result_headline(done, ended_early))
        self._result_detail_var.set(presenter.result_detail(
            rows.get("Save to", ""), rows.get("Save as", ""), not_started))
        self._result_show_btn.config(
            text=f"  {presenter.result_show_button(done)}  ")
        self._set_button_enabled(self._result_show_btn, done > 0)
        edge = self.CLR_SUCCESS_FG if done and not ended_early             else C.TEXT_SECONDARY
        self._result_card_edge.configure(background=edge)
        if self._run_card_edge.winfo_manager():
            self._run_card_edge.pack_forget()
        if not self._result_card_edge.winfo_manager():
            self._result_card_edge.pack(
                fill="x", pady=(0, self._s(2)),
                **self._pane_position(before=self._plan_card))
        self._failure_strip_var.set(presenter.failure_strip(
            [Path(p).name for p in failed_paths]))
        if failed_paths:
            if not self._failure_strip_edge.winfo_manager():
                self._failure_strip_edge.pack(
                    fill="x", pady=(0, self._s(8)),
                    **self._pane_position(before=self._plan_card))
        elif self._failure_strip_edge.winfo_manager():
            self._failure_strip_edge.pack_forget()

    def _hide_result_card(self) -> None:
        """Take the last run's outcome down."""
        for widget in (self._result_card_edge, self._failure_strip_edge):
            if widget.winfo_manager():
                widget.pack_forget()

    def _show_run_card(self) -> None:
        """Put the running file's card back above the transcript."""
        if not self._run_card_edge.winfo_manager():
            self._run_card_edge.pack(fill="x", pady=(0, self._s(8)),
                                     before=self._detail_notebook)

    def _pane_position(self, before) -> dict:
        """Pack *before* that widget when it is on screen, else at the end."""
        if before is not None and before.winfo_manager():
            return {"before": before}
        if self._run_details_frame.winfo_manager():
            return {"before": self._run_details_frame}
        return {}

    def _show_run_outputs(self) -> None:
        """Show the transcripts this run produced in the folder they went to."""
        for path_str in self.file_paths:
            written = self.file_outputs.get(path_str)
            if written:
                self._show_transcripts(path_str)
                return
        self.open_output_folder()

    def _hide_plan_card(self) -> None:
        """Take the plan card down — the run itself is what the pane shows.

        Its subtitle goes with it: the line above the pane describes what
        the pane is showing, and that is no longer a plan.
        """
        if self._plan_card.winfo_manager():
            self._plan_card.pack_forget()
        self._run_subtitle.configure(text="")

    def _show_plan_card(self) -> None:
        """Put the plan card back and state what a Start would take on.

        The card is on screen whenever Start can be pressed, so a returning
        user reads the plan beside the button.
        """
        if not self._plan_card.winfo_manager():
            self._plan_card.pack(fill="x", before=self._run_details_frame
                                 if self._run_details_frame.winfo_manager()
                                 else None)
        self._refresh_plan_card()

    def _refresh_plan_card(self) -> None:
        """Re-read every setting the plan card states."""
        if not hasattr(self, "_plan_value_labels"):
            return
        for key, value in self._plan_row_values():
            label = self._plan_value_labels.get(key)
            if label is not None:
                label.configure(text=value)
        ready = "[hub]" not in self.model_var.get()
        self._plan_readiness_label.configure(
            text=self._plan_readiness_line(),
            foreground=self.CLR_SUCCESS_FG if ready else C.TEXT_SECONDARY)
        if self._plan_card.winfo_manager():
            self._run_subtitle.configure(text=self._plan_subtitle())

    def _init_panel_ratio_once(self, _event=None) -> None:
        """One-shot: set the idle 60/40 split as soon as the paned window
        has real width (a plain <Map> can fire while width is still 1)."""
        if self._panel_ratio_initialized or self._paned.winfo_width() <= 50:
            return
        self._panel_ratio_initialized = True
        self._set_panel_ratio(0.6)

    def _apply_panel_ratio(self, default: float) -> None:
        """State-transition ratio changes honor a user-dragged sash."""
        ratio = self._user_panel_ratio
        self._set_panel_ratio(ratio if ratio is not None else default)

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
            self._grip_canvas.place(
                in_=self._paned,
                x=sash_x - self._grip_w // 2,
                y=y,
            )
        except Exception:
            pass  # sash or widget not yet available

    def _on_grip_enter(self, _event) -> None:
        self._grip_canvas.configure(background=C.SASH_BG_HOVER, cursor="sb_h_double_arrow")
        self._grip_canvas.itemconfigure(self._grip_pill_id, fill=C.SASH_GRIP_HOVER)

    def _on_grip_leave(self, _event) -> None:
        self._grip_canvas.configure(background=C.BG_PRIMARY, cursor="")
        self._grip_canvas.itemconfigure(self._grip_pill_id, fill=C.SASH_GRIP)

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
        # Remember the user's chosen split so state transitions honor it.
        try:
            total = self._paned.winfo_width()
            if total > 50:
                self._user_panel_ratio = self._paned.sashpos(0) / total
        except Exception:
            pass

    def _update_statusbar_file_info(self) -> None:
        """Update the right side of the status bar with file count + total duration."""
        n = len(self.file_paths)
        if n == 0:
            self._statusbar_right.config(text="")
            return
        dur_str = self._batch_duration_str()
        text = plural(n, "file")
        if dur_str:
            text += f"  \u00b7  {dur_str}"
        self._statusbar_right.config(text=text)

    # --- Speed presets ---------------------------------------------------

    # The engine values per preset live in core/settings.py, beside the
    # defaults they seed; only the wording below is the dialog's own.
    SPEED_PRESETS = ENGINE_SPEED_PRESETS

    # Output formats as the sentence names them.
    _FORMAT_SHORT = {"txt": "Text", "srt": "Subtitles", "json": "Data file"}

    # --- The sentence layer -----------------------------------------------
    # The everyday choices read as two sentences; each underlined phrase is
    # a chip that opens a small menu of the alternatives. The tk variables
    # stay the single model — the sentence is a view over them, recomposed
    # by traces, so Reset to recommended and the Fine-tune interplay work
    # exactly as they do for any other control.

    # One phrase per preset — the sentence and the accuracy menu both read
    # this table (a test holds the menu labels to it), so they cannot drift.
    _PRESET_PHRASES = {
        "fast": "as fast as possible",
        "balanced": "with balanced speed and accuracy",
        "quality": "as accurately as possible",
        "custom": "with custom fine-tune settings",
    }

    # Menu tables: (value, label, trade-off, recommended). The recommended
    # badge marks the shipped default from CONFIG_DEFAULTS.
    _ACCURACY_MENU = (
        ("fast", "As fast as possible",
         "Quickest results, rougher text. Good for drafts and very long "
         "recordings.", False),
        ("balanced", "With balanced speed and accuracy",
         "Good accuracy at a sensible speed.", False),
        ("quality", "As accurately as possible",
         "The best transcript it can produce. Slower.", True),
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

    _SPEAKERS_MENU = tuple(
        [("0", "Automatic",
          "HebrewScribe counts the speakers itself.", True)]
        + [(str(n), plural(n, "speaker"), "", False)
           for n in range(1, 11)])

    _OVERWRITE_MENU = (
        (False, "Keep both copies",
         "A transcript that would land on an existing file is saved under "
         "a new name; nothing is lost.", True),
        (True, "Replace the old one",
         "The old transcript is deleted, not moved to the Recycle Bin.",
         False),
    )

    # The plan card's Speakers chip. Its labels are the card's own words, so
    # the ticked row reads exactly as the chip above it.
    _SPEAKER_LABELS_MENU = (
        (False, presenter.speakers_row(False),
         "The transcript reads straight through, and the run is quicker.",
         True),
        (True, presenter.speakers_row(True),
         "Each speaker's turns are labelled. The run takes longer.", False),
    )

    # The plan card's Language chip. A language is a fact about the audio
    # rather than a preference, so no row carries a recommended badge.
    _LANGUAGE_MENU = tuple(
        (code, LANGUAGE_DISPLAY.get(code, code), "", False)
        for code in LANGUAGE_OPTIONS)

    def _accuracy_phrase(self) -> str:
        """The speed-vs-accuracy choice as the sentence says it."""
        return self._PRESET_PHRASES.get(self.speed_preset_var.get(),
                                        self._PRESET_PHRASES["custom"])

    def _formats_phrase(self) -> str:
        """The checked output formats as the sentence says them."""
        chosen = [self._FORMAT_SHORT[fmt]
                  for fmt, var in self.format_vars.items() if var.get()]
        return " + ".join(chosen) if chosen else "no output files"

    def _translation_phrase(self) -> str:
        """The translation choice as the sentence says it."""
        return ("translating it to English"
                if self.task_var.get() == "translate"
                else "keeping the spoken language")

    @classmethod
    def _speakers_within_menu(cls, value) -> str:
        """A saved speaker count, as a string this app can work with.

        Only a value that means nothing — not a number, or negative — comes
        back as automatic counting. A number above what the menu lists is
        kept: an earlier version took this as free text, the pipeline accepts
        any count, and someone who set 12 for a twelve-person meeting meant
        it. What was wrong was the menu claiming "Automatic" underneath a
        sentence that said twelve; _fill_chip_menu now ticks nothing when the
        value is not one of its own.
        """
        try:
            n = int(str(value).strip())
        except (ValueError, TypeError):
            return "0"
        return str(n) if n > 0 else "0"

    def _speakers_phrase(self) -> str:
        """The speaker-count choice as the sentence says it.

        Reads the count through _speakers_within_menu so the sentence and the
        menu beside it can only agree: one rule for what a saved value means,
        applied in both places.
        """
        n = int(self._speakers_within_menu(self.num_speakers_var.get()))
        return plural(n, "speaker") if n > 0 else (
            "speakers counted automatically")

    def _overwrite_phrase(self) -> str:
        """The existing-transcript choice as the sentence says it."""
        return ("replace the old one" if self.overwrite_outputs_var.get()
                else "keep both copies")

    def _sentence1_segments(self) -> list:
        """The first sentence as (text, chip-key) segments, in reading
        order. The tail is static on purpose: speaker identification runs
        only when the main window's toggle says so, and the sentence must
        not claim otherwise."""
        return [
            ("Transcribe ", None),
            (self._accuracy_phrase(), "accuracy"),
            (" into ", None),
            (self._formats_phrase(), "formats"),
            (", ", None),
            (self._translation_phrase(), "translation"),
            (", with ", None),
            (self._speakers_phrase(), "speakers"),
            (" when “Identify speakers” is on.", None),
        ]

    def _sentence2_segments(self) -> list:
        """The second sentence: what happens to an existing transcript."""
        return [
            ("If a transcript already exists, ", None),
            (self._overwrite_phrase(), "overwrite"),
            (".", None),
        ]

    def _choose_language(self, code: str) -> None:
        """Language menu items land here.

        Goes through the display var so the plan card's chip and the language
        control take one route: the reverse lookup that follows keeps the two
        readings of the language from drifting apart.
        """
        self._lang_display_var.set(LANGUAGE_DISPLAY.get(code, code))
        self._on_language_display_changed()

    def _choose_speaker_labels(self, value: bool) -> None:
        """The plan card's Speakers menu items land here.

        This is the toggle a run reads, so the card states what the next run
        will do rather than a count it may never use.
        """
        self.diarize_var.set(value)

    def _choose_translation(self, value: str) -> None:
        """Translation menu items land here."""
        self.task_var.set(value)

    def _choose_speakers(self, value: str) -> None:
        """Speaker-count menu items land here."""
        self.num_speakers_var.set(value)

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
        """Update the state banner: color + text based on app state.

        Uses a brief fade animation when transitioning between states.
        """
        color_map = {
            "idle":     (self.CLR_IDLE_BG,    self.CLR_IDLE_FG),
            "ready":    (self.CLR_IDLE_BG,    self.CLR_IDLE_FG),
            "running":  (self.CLR_RUNNING_BG, self.CLR_RUNNING_FG),
            "paused":   (self.CLR_PAUSED_BG,  self.CLR_PAUSED_FG),
            "complete": (self.CLR_SUCCESS_BG,  self.CLR_SUCCESS_FG),
            "error":    (self.CLR_ERROR_BG,    self.CLR_ERROR_FG),
        }
        target_bg, fg = color_map.get(state, color_map["idle"])
        if not self._banner_frame.winfo_manager():
            # Always packed (invisible strip when idle) so the banner's
            # appearance never shifts the whole layout down by a row.
            self._banner_frame.pack(fill="x", pady=(4, 0), in_=self._header_frame)
        if state == "idle" and not text:
            self._banner_last_state = "idle"
            self._banner_frame.configure(background=C.BG_PRIMARY)
            self._banner_label.configure(text="", background=C.BG_PRIMARY)
            return
        self._banner_label.configure(text=text, foreground=fg)
        # Animate background transition
        prev_state = getattr(self, "_banner_last_state", "idle")
        self._banner_last_state = state
        if prev_state != state:
            self._animate_banner_bg(target_bg, steps=4, interval=40)
        else:
            self._banner_frame.configure(background=target_bg)
            self._banner_label.configure(background=target_bg)

    def _animate_banner_bg(self, target_hex: str, steps: int = 4, interval: int = 40) -> None:
        """Fade the banner background to target color over `steps` frames."""
        try:
            current_hex = self._banner_frame.cget("background")
            cr, cg, cb = self._hex_to_rgb(current_hex)
            tr, tg, tb = self._hex_to_rgb(target_hex)
        except (ValueError, TypeError):
            self._banner_frame.configure(background=target_hex)
            self._banner_label.configure(background=target_hex)
            return
        for i in range(1, steps + 1):
            frac = i / steps
            r = int(cr + (tr - cr) * frac)
            g = int(cg + (tg - cg) * frac)
            b = int(cb + (tb - cb) * frac)
            color = f"#{r:02x}{g:02x}{b:02x}"
            self.after(i * interval, self._set_banner_color, color)

    def _set_banner_color(self, color: str) -> None:
        """Apply a single color to both banner frame and label."""
        try:
            self._banner_frame.configure(background=color)
            self._banner_label.configure(background=color)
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

        if queued > 0 and has_history:
            parts = []
            if done > 0:
                parts.append(f"{done} done")
            if failed > 0:
                parts.append(f"{failed} failed")
            if counts[CANCELLED] > 0:
                parts.append(f"{counts[CANCELLED]} cancelled")
            if counts[QUEUED] > 0:
                parts.append(f"{counts[QUEUED]} queued")
            self._update_banner("ready", " \u00b7 ".join(parts) + " \u2014 ready to continue")
            self.title(APP_TITLE)
            self._taskbar.clear()
            self.start_button.config(text=f"  Continue ({plural(queued, 'file')})  ")
        elif queued > 0:
            self._update_banner("idle", f"{plural(queued, 'file')} queued \u2014 ready to start")
            self.title(APP_TITLE)
            self._taskbar.clear()
            self.start_button.config(text="  Start transcription  ")
        elif done > 0 and failed == 0:
            # All done, nothing pending — keep completion banner
            pass
        elif failed > 0:
            # Has failures, nothing queued — keep error banner
            pass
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
                self.title(f"Loading model\u2026 \u2014 {APP_TITLE}")
                self._taskbar.set_state(TaskbarProgress.TBPF_NORMAL)
                self._update_banner("running", "Loading model\u2026")
                self._hide_plan_card()
                self._apply_panel_ratio(0.40)
                return
            pct_str = f" \u00b7 {file_pct:.0f}%" if file_pct >= 0 else ""
            filename = bidi_name(filename)  # Hebrew names + digits scramble without an RTL base
            self.title(f"[{idx}/{total}{pct_str}] {filename} \u2014 {APP_TITLE}")
            self._taskbar.set_state(TaskbarProgress.TBPF_NORMAL)
            if total > 0:
                done_frac = max(0, idx - 1) + (file_pct / 100.0 if file_pct >= 0 else 0)
                self._taskbar.set_progress(int(done_frac * 1000), total * 1000)
            # Banner: show running state with file info
            banner_text = f"Transcribing {idx}/{total}: {filename}" + (f" ({file_pct:.0f}%)" if file_pct >= 0 else "")
            self._update_banner("running", banner_text)
            # Hide idle panel if visible; shift panels to favor run details
            self._hide_plan_card()
            self._apply_panel_ratio(0.40)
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
                banner_text = f"{word}: {plural(done, 'file')} done"
                if failed > 0:
                    banner_text += f", {failed} failed"
                self._update_banner("paused", banner_text)
                self._notify_completion(kwargs.get("message", "Transcription complete."))
                self._apply_panel_ratio(0.50)
                return
            if failed > 0:
                title_tag = f"[Done: {done}, {failed} failed]"
            else:
                title_tag = f"[Done: {done}]"
            if wall_str:
                title_tag += f" ({wall_str})"
            self.title(f"{title_tag} \u2014 {APP_TITLE}")
            if failed > 0:
                self._taskbar.set_state(TaskbarProgress.TBPF_ERROR)
                self._taskbar.set_progress(done * 1000, (done + failed) * 1000)
                banner_text = f"Completed: {done} done, {failed} failed"
                if wall_str:
                    banner_text += f" ({wall_str})"
                self._update_banner("error", banner_text)
            else:
                self._taskbar.set_progress(1000, 1000)
                self._taskbar.clear()
                banner_text = f"Completed: {plural(done, 'file')} transcribed"
                if wall_str:
                    banner_text += f" in {wall_str}"
                self._update_banner("complete", banner_text)
            self._notify_completion(kwargs.get("message", "Transcription complete."))
            self._apply_panel_ratio(0.50)  # balanced on completion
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
            banner_text = "Run failed — see the log for details"
            if wall_str:
                banner_text += f" ({wall_str})"
            self._update_banner("error", banner_text)
            # First line only: the message may carry a full traceback (already
            # in the raw log), which must not be pushed into an OS notification.
            self._notify_completion(message.split("\n", 1)[0].strip() or "Run failed.")
            self._apply_panel_ratio(0.50)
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
        """Show/hide the empty-state overlay depending on whether files exist."""
        if self.file_paths:
            self._empty_frame.grid_remove()
        else:
            self._empty_frame.grid()
            self._empty_frame.lift()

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

    def _show_file_error(self, path_str: Optional[str] = None) -> None:
        """Display the stored error message for a file.

        Named or not: the context menu acts on the selection, a click in the
        Transcript column names the row it landed on.
        """
        if path_str is None:
            selected = self.file_tree.selection()
            if not selected:
                return
            item_to_path = {v: k for k, v in self.file_items.items()}
            path_str = item_to_path.get(selected[0], "")
        error = self.file_errors.get(path_str)
        if error:
            messagebox.showerror(f"Error: {bidi_name(Path(path_str).name)}",
                                 error, parent=self)
        else:
            messagebox.showinfo("No error", "No error recorded for this file.", parent=self)

    def _on_tree_double_click(self, event) -> None:
        """Double-click on a failed row shows its full error."""
        row_id = self.file_tree.identify_row(event.y)
        if not row_id:
            return
        item_to_path = {v: k for k, v in self.file_items.items()}
        path_str = item_to_path.get(row_id, "")
        if path_str and path_str in self.file_errors:
            messagebox.showerror(f"Error: {bidi_name(Path(path_str).name)}",
                                 self.file_errors[path_str], parent=self)

    def _hovered_row_path(self) -> str:
        """The full path of the row under the pointer, for its tooltip."""
        if not self._hover_row_id:
            return ""
        for path_str, item_id in self.file_items.items():
            if item_id == self._hover_row_id:
                return path_str
        return ""

    def _on_tree_hover(self, event) -> None:
        """Highlight the row under cursor with a subtle tint."""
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
        self._row_tip._schedule()

    def _on_tree_leave(self, event) -> None:
        """Remove hover highlight when cursor leaves the tree."""
        if self._hover_row_id and self.file_tree.exists(self._hover_row_id):
            tags = self.file_tree.item(self._hover_row_id, "tags")
            new_tags = tuple(t for t in tags if t != "hover")
            self.file_tree.item(self._hover_row_id, tags=new_tags)
        self._hover_row_id = None
        self._row_tip._cancel()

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

    def _is_queued(self, path_str: str) -> bool:
        """Whether *path_str* may still change places in the queue.

        A file is movable while it is queued; once the run has taken it, its
        place is settled. The queue answers, not the row that shows it.
        """
        return self.file_status.get(path_str, QUEUED) == QUEUED

    def _is_movable_index(self, idx: int) -> bool:
        """Whether the file at index *idx* may still change places."""
        return self._is_queued(self.file_paths[idx])

    def _move_selected(self, direction: str) -> None:
        """Move selected Queued rows in the given direction.

        direction: 'top', 'up', 'down', 'bottom'.
        Non-Queued rows are silently ignored. Immovable rows block movement.
        """
        # The single point the toolbar, the context menu and the Alt-arrow
        # accelerators all converge on. Without this the keyboard path still
        # reordered a running batch while the buttons sat correctly greyed.
        if self._run_active():
            return
        selected = self.file_tree.selection()
        if not selected:
            return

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
            return

        movable_indices.sort()
        movable_set = set(movable_indices)
        moving_paths = [self.file_paths[i] for i in movable_indices]

        # Compute the new order on a copy; the queue adopts it in
        # one atomic step. No run is active here (guarded above),
        # so the snapshot cannot go stale under the worker.
        order = list(self.file_paths)
        if direction == "up":
            # Process ascending: each row swaps with the row above if it's
            # not immovable. Track actual positions as we mutate.
            positions = list(movable_indices)  # current positions, updated after each swap
            for pi, pos in enumerate(positions):
                target = pos - 1
                if target < 0:
                    continue
                # Check if target is occupied by another movable item (already moved)
                if target in set(positions[:pi]):
                    continue  # blocked by sibling that couldn't move
                # Check if target is immovable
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
            return
        self._queue.reorder(order)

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
        """Nothing is movable: disable all four and publish that."""
        self._move_capability = {"top": False, "up": False,
                                 "down": False, "bottom": False}
        for btn in (self._btn_move_top, self._btn_move_up,
                    self._btn_move_down, self._btn_move_bottom):
            self._set_button_enabled(btn, False)

    def _update_move_button_state(self) -> None:
        """Enable/disable move buttons based on selection state."""

        selected = self.file_tree.selection()
        # Reordering a batch that is already running has no effect on it, so
        # the controls are unavailable for the duration.
        if self._run_active() or not selected:
            self._clear_move_capability()
            return

        # Map selected items to indices
        item_to_path = {v: k for k, v in self.file_items.items()}
        path_to_idx = {p: i for i, p in enumerate(self.file_paths)}
        queued_indices = []
        for item_id in selected:
            path = item_to_path.get(item_id)
            if path is None:
                continue
            idx = path_to_idx.get(path)
            if idx is not None and self._is_movable_index(idx):
                queued_indices.append(idx)

        if not queued_indices:
            self._clear_move_capability()
            return

        queued_indices.sort()

        # Check top boundary: can any selected queued row move up?
        can_up = False
        for qi in queued_indices:
            if qi > 0 and (self._is_movable_index(qi - 1) or (qi - 1) in queued_indices):
                # Not already at top or blocked
                can_up = True
                break
            elif qi > 0 and not self._is_movable_index(qi - 1) and (qi - 1) not in queued_indices:
                # Blocked by immovable wall
                continue
            # At index 0 — can't move up
        # Check top boundary more precisely: is the block already at the topmost possible position?
        first_possible = 0
        for i in range(len(self.file_paths)):
            if self._is_movable_index(i):
                first_possible = i
                break
            first_possible = i + 1
        at_top = queued_indices[0] <= first_possible

        # Check bottom boundary
        last_possible = len(self.file_paths) - 1
        for i in range(len(self.file_paths) - 1, -1, -1):
            if self._is_movable_index(i):
                last_possible = i
                break
            last_possible = i - 1
        at_bottom = queued_indices[-1] >= last_possible

        can_down = False
        for qi in reversed(queued_indices):
            if qi < len(self.file_paths) - 1 and (self._is_movable_index(qi + 1) or (qi + 1) in queued_indices):
                can_down = True
                break

        top = not at_top
        up = can_up and not at_top
        down = can_down and not at_bottom
        bottom = not at_bottom
        self._set_button_enabled(self._btn_move_top, top)
        self._set_button_enabled(self._btn_move_up, up)
        self._set_button_enabled(self._btn_move_down, down)
        self._set_button_enabled(self._btn_move_bottom, bottom)
        # Published so the context menu offers exactly what the toolbar does.
        self._move_capability = {"top": top, "up": up,
                                 "down": down, "bottom": bottom}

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

    def _set_run_bar_split(self, speakers: bool) -> None:
        """Give the run card one bar, or two even halves when the run is
        also identifying speakers."""
        if speakers:
            self._speaker_bar_column.grid(row=0, column=0, sticky="ew",
                                          padx=(0, self._s(6)))
            self._transcribe_bar_column.grid(row=0, column=1, sticky="ew",
                                             columnspan=1)
        else:
            self._speaker_bar_column.grid_remove()
            self._transcribe_bar_column.grid(row=0, column=0, sticky="ew",
                                             columnspan=2)

    def _toggle_run_details(self) -> None:
        """Open or close the run's own totals under the file's progress."""
        self._run_details_open = not self._run_details_open
        if self._run_details_open:
            self._refresh_run_details()
            self._run_details_panel.pack(fill="x", pady=(self._s(12), 0))
            self._run_details_link.configure(text="Details ▴")
        else:
            self._run_details_panel.pack_forget()
            self._run_details_link.configure(text="Details ▾")

    def _refresh_run_details(self) -> None:
        """Restate the run's totals, while anyone is reading them."""
        if not getattr(self, "_run_details_open", False):
            return
        self._run_details_var.set("\n".join(self._run_details_lines()))

    def _render_run_progress(self, payload: dict) -> None:
        """Draw one file's progress on the run card.

        The single point where the engine's per-pass percentages become the
        one figure the card leads with. Whether the bar splits is the run's
        own choice, fixed at Start — a checkbox toggled mid-run must not
        redraw the pass that is already under way.
        """
        phase = payload.get("phase", "")
        percent = payload.get("percent", 0.0)
        left, right = presenter.split_progress(phase, percent,
                                               self._run_diarize)
        whole = presenter.file_percent(phase, percent, self._run_diarize)
        self._run_pct_var.set(f"{whole:.0f}%")
        self._current_file_pct = whole
        if left is not None:
            self._speaker_progress["value"] = left
        self.current_progress["value"] = right
        self._run_time_left_var.set(presenter.time_left_line(
            presenter.duration_words(self._last_file_eta_s)))

    def _show_run_paused(self, paused: bool) -> None:
        """Restyle the run card for a pause. The figures do not move: the
        run is where it was, and says so when it resumes."""
        self._run_time_left_var.set(presenter.time_left_line(
            presenter.duration_words(self._last_file_eta_s), paused=paused))
        colour = self.CLR_PAUSED_FG if paused else self.CLR_RUNNING_ACCENT
        self._run_card_edge.configure(background=colour)
        self._run_pct_label.configure(foreground=colour)

    def _run_details_lines(self) -> List[str]:
        """The run's own totals, as the sentences behind Details."""
        done = self._batch_audio_done + getattr(
            self, "_batch_audio_done_current", 0.0)
        total = self._run_audio_total()
        working = self._elapsed(self._batch_wall_start)
        speed = self._last_batch_speed
        words = presenter.duration_words
        return presenter.run_details(
            words(done) if done > 0 else None,
            words(total) if total > 0 else None,
            words(self._last_batch_eta_s) if self._last_batch_eta_s else None,
            words(working) if working > 0 else None,
            words(3600.0 / speed) if speed and speed > 0 else None,
        )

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
        """Re-point the batch progress bar and counter at the current total."""
        if not self._run_active():
            return
        total = self.run_total()
        self._current_file_total = total
        self.overall_progress["maximum"] = total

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

        Two conditions disable the button and they overlap: a run can start
        during a scan and finish before it. Both callers ask here instead of
        deciding for themselves, so neither can release the button while the
        other still needs it held.

        The run lock is read from its flag rather than through _run_active():
        a finished run releases the controls from the event handler while the
        worker thread is still tearing down, so the predicate would report a
        run in progress and leave the button disabled with nothing left to
        release it.
        """
        scanning = self._folder_scan_active()
        self._btn_add_folder.configure(
            text="\u231b Scanning\u2026" if scanning else "Add folder")
        self._set_button_enabled(self._btn_add_folder,
                                 not scanning and not self._run_locked)

    def _set_run_locked(self, locked: bool) -> None:
        """Freeze/unfreeze every control that must not be used mid-run.

        One owner for the whole set. Add, Clear, Remove, the empty-state Add
        button, "Retry failed" and the Settings dialog all answer to this method
        rather than deciding for themselves, so they cannot disagree — and
        "Retry failed" in particular can never re-queue rows into a running
        batch.
        """
        self._run_locked = locked
        self._update_queue_button_state()
        self._update_move_button_state()
        self._set_button_enabled(self._btn_add_files, not locked)
        self._update_add_button_state()
        if getattr(self, "_empty_add_btn", None) is not None:
            self._set_button_enabled(self._empty_add_btn, not locked)
        if getattr(self, "_retry_btn", None) is not None:
            self._set_button_enabled(self._retry_btn, not locked)
        if getattr(self, "_adv_btn", None) is not None:
            self._set_button_enabled(self._adv_btn, not locked)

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
        # The plan card states these same choices, so it follows them.
        for var in (self.language_var, self.speed_preset_var,
                    self.diarize_var, self.output_dir_var, self.model_var):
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

    def _check_readiness(self, worker_finished: bool = False) -> None:
        """Evaluate whether the app is ready to start, update label and button state.

        worker_finished=True bypasses the run-active guard: during the
        done/failed/fatal_error drain the worker thread may still be tearing
        down, yet the run is logically over and the Start button must be
        released now — nothing re-fires this check afterwards.
        """
        if self._recording_active():
            return  # don't overwrite the controls dictation is holding
        if not worker_finished and self._run_active():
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
            # Missing prerequisites are neutral guidance; only genuinely
            # invalid input (unparseable/out-of-range values) earns red.
            neutral = {"No audio files added", "No model selected",
                       "No output folder", "No output format selected"}
            invalid = [i for i in issues if i not in neutral]
            self.readiness_label.configure(
                foreground=C.STATUS_ERROR_FG if invalid else C.TEXT_TERTIARY)
            self._set_button_enabled(self.start_button, False)
        else:
            self.readiness_var.set("")
            self._set_button_enabled(self.start_button, True)

    def _sync_preset_from_values(self) -> None:
        """Update the preset dropdown to reflect whether current values match a preset."""
        detected = self._detect_preset_from_values()
        if detected != self.speed_preset_var.get():
            self.speed_preset_var.set(detected)

    def _populate_backends(self) -> None:
        """Fill the engine list from what is on the path.

        Located, not imported: importing an engine costs seconds, because it
        loads the native libraries it transcribes with, and this runs while
        the window is still waiting to be drawn. The engine is imported where
        it is used — by the worker thread at Start, and by Run test, which is
        the check that reports an engine that is present but cannot load.
        """
        backends = []
        if is_package_installed("whisper"):
            backends.append("openai-whisper")
        if is_package_installed("faster_whisper"):
            backends.append("faster-whisper")
        # Neither engine present: keep both listed so the combobox is not
        # empty, but remember it so _check_readiness can say so instead of
        # letting Start fail with an ImportError traceback mid-run.
        self._no_engine_installed = not backends
        if not backends:
            backends = ["faster-whisper", "openai-whisper"]

        self.backend_combo["values"] = backends
        preferred = self.config_data.get("last_backend")
        self.backend_var.set(preferred if preferred in backends else backends[0])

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

        # Phase 1: collect raw data. Language affinity is read off each
        # model's identity here, while it is still in hand.
        # local_raw: {friendly_name -> (label, actual_path, lang)}
        # hub_raw:   {friendly_name -> (label, repo, lang)}
        local_raw: dict[str, tuple[str, str, Optional[str]]] = {}
        hub_raw: dict[str, tuple[str, str, Optional[str]]] = {}

        if backend == "openai-whisper":
            cached = detect_openai_cached_models()
            for model in cached:
                label = friendly_label(model, "local")
                local_raw[model] = (label, model, model_lang(model))
            for model in OPENAI_MODELS:
                if model not in cached:
                    label = friendly_label(model, "hub")
                    hub_raw[model] = (label, model, model_lang(model))
        else:
            extra_roots = self.config_data.get("extra_model_roots", [])
            local_models = [
                (friendly_label(name, "local", path), name, path)
                for name, path in
                detect_faster_whisper_local_models(extra_roots)
            ]
            local_models.sort(key=lambda x: x[0].lower())
            for label, name, actual in local_models:
                # The dedup key is the display name the label leads with
                friendly, _, _ = parse_model_label(label)
                local_raw[friendly] = (label, actual, model_lang(name))
            for repo in FASTER_WHISPER_MODELS:
                label = friendly_label(repo, "hub")
                friendly, _, _ = parse_model_label(label)
                # Only add hub entry if not already local
                if friendly not in local_raw:
                    hub_raw[friendly] = (label, repo, model_lang(repo))

        # Phase 2: build deduplicated entry list
        # Each entry: (label, source) where source is "local" or "hub"
        entries: list[tuple[str, str]] = []
        for _key, (label, actual, mlang) in local_raw.items():
            self.model_map[label] = actual
            self.model_langs[label] = mlang
            entries.append((label, "local"))
        for _key, (label, repo, mlang) in hub_raw.items():
            self.model_map[label] = repo
            self.model_langs[label] = mlang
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

        # Keep hidden combobox in sync for any code reading model_combo["values"]
        all_labels = [e[0] for e in entries]
        self.model_combo["values"] = all_labels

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
        """Add *new_files* to the queue. Returns how many were added, or None
        if a run is in progress and nothing was considered at all."""
        # Adding while a run is active corrupts the batch accounting: idx/
        # total and the progress maxima are frozen at start ("Transcribing
        # 4/3"). Guards every entry path, including drag-and-drop.
        if self._run_active():
            self.log("Cannot add files while transcription is running.")
            self.bell()
            # The activity log is not the visible tab during a run, so the log
            # line alone was invisible; the self-test refuses with a modal for
            # the same situation.
            self._notify_run_busy("files can't be added.", defer=True)
            return None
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
        if added and self._result_card_edge.winfo_manager():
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
            if dur is not None:
                self.event_queue.put(("file_duration", {"path": path_str, "duration": dur}))

    @staticmethod
    def _status_tag(status: str) -> str:
        """The Treeview tag that colours a row at status *status*.

        One tag per status the row can show, and anything else falls back to
        the queued colour rather than leaving the row untagged.
        """
        return status if status in (*STATUS_CODES, READING) else QUEUED

    def _transcript_cell(self, path_str: str, status: str) -> str:
        """What *path_str*'s Transcript column offers."""
        return presenter.transcript_action(
            status, has_outputs=bool(self.file_outputs.get(path_str)))

    def _row_cells(self, path_str: str) -> tuple:
        """One row's three value cells, each from the state that owns it: the
        probed duration, the queue's status, and the file's transcripts.

        A finished row whose transcript is on screen says Reading instead —
        the queue's status is unchanged; what moved is the display.
        """
        status = self.file_status.get(path_str, QUEUED)
        shown = READING if (status == DONE
                            and path_str == self._reading_path) else status
        return (format_hms(self.file_durations.get(path_str)),
                presenter.status_text(shown),
                self._transcript_cell(path_str, status))

    def _tree_file_display(self, name: str) -> str:
        """Elide a filename to the File column and give RTL names a proper
        bidi base — Treeview hard-clips mid-glyph and scrambles mixed
        Hebrew/digits/extension names otherwise. Display-only."""
        return bidi_name(self._elide_middle(name))

    def _elide_middle(self, name: str) -> str:
        """Middle-ellipsize a filename to fit the current File column width."""
        try:
            width = int(self.file_tree.column("#0", "width")) - self._s(28)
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
        statuses = self.file_status
        for idx, path_str in enumerate(self.file_paths):
            status = statuses.get(path_str, QUEUED)
            tag = self._status_tag(status)
            # alternating row stripe
            tags = (tag, "stripe") if idx % 2 == 1 else (tag,)
            item_id = self.file_tree.insert(
                "", "end",
                text=self._tree_file_display(Path(path_str).name),
                values=self._row_cells(path_str),
                tags=tags)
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
        current = self.file_status.get(path_str, QUEUED)
        if current == DONE and path_str == self._reading_path:
            current = READING
        self.file_tree.item(item_id, values=self._row_cells(path_str),
                            tags=(self._status_tag(current),))

    def _on_tree_click(self, event) -> None:
        """A click in the Transcript column acts on the row it landed on.

        The column offers one thing per status, so the click does what that
        row's cell says: show a finished file's transcripts, or the reason
        one did not work.
        """
        row_id = self.file_tree.identify_row(event.y)
        if not row_id:
            return
        item_to_path = {v: k for k, v in self.file_items.items()}
        path_str = item_to_path.get(row_id)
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

    def _show_transcripts(self, path_str: str) -> None:
        """Show one file's transcripts in the folder they were written to."""
        written = self.file_outputs.get(path_str)
        if not written:
            return
        target = Path(written[0])
        try:
            reveal_path(target)
        except Exception:
            logger.debug("Could not show %s", target, exc_info=True)
            messagebox.showerror(
                "Could not show the transcripts",
                "HebrewScribe could not hand this folder to the file "
                "manager. The transcripts are here:\n\n"
                f"{target.parent}",
                parent=self)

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
        # The error goes with the row. Left behind, it keeps "Retry failed"
        # on screen after a later run in which nothing failed.
        for path_str in selected_paths:
            self.file_errors.pop(path_str, None)
            self.file_outputs.pop(path_str, None)
            self.file_previews.pop(path_str, None)
        # The bar is driven by file_errors, which may have just emptied.
        if not self._run_active():
            self._show_done_controls(bool(self.file_errors))
        self.refresh_file_tree()
        self._refresh_run_total()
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
        # Clearing is a full session reset (queue + activity log + stats), which
        # is broader than the button label implies — confirm when run history
        # would be lost. Not gated on _log_entries: adding files already logs,
        # so that would make the confirm fire on every click.
        counts = self._count_by_status()
        if (self._session_run_count > 0 or counts[DONE] > 0
                or counts[FAILED] > 0 or counts[CANCELLED] > 0):
            if not messagebox.askyesno(
                    "Clear session",
                    "Clear the file list and this session's activity log and statistics?",
                    parent=self):
                return
        self._queue.clear()
        self.file_errors.clear()
        self.file_outputs.clear()
        self.file_previews.clear()
        self._reading_path = None
        self._hide_result_card()
        self.file_durations.clear()
        # The "Retry failed" bar is driven by file_errors, which we just
        # emptied; leaving it up gave an enabled button whose only reply was
        # "No failed or cancelled files in the queue."
        self._hide_done_controls()
        # Reset session accumulators — this is the explicit "start over"
        self._session_audio_total = 0.0
        self._session_wall_total = 0.0
        self._session_done_count = 0
        self._session_failed_count = 0
        self._session_run_count = 0
        # Clear structured log
        self._log_entries.clear()
        self._log_run_id = 0
        if hasattr(self, "_activity_tree"):
            self._activity_tree.delete(*self._activity_tree.get_children())
        self.log_text.delete("1.0", "end")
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
        self.log("Cleared the session: file list, activity log and statistics.")

    def update_overall_summary(self, done: int = -1, failed: int = -1, running: int = -1) -> None:
        total = len(self.file_paths)
        self._check_readiness()
        self._update_statusbar_file_info()
        if total == 0:
            self.overall_summary_var.set("0 files queued")
            return
        # If caller didn't provide counts, scan the tree for truth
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
        # The plan card counts the same files and their audio.
        self._refresh_plan_card()

    def _batch_duration_str(self) -> str:
        """Return total audio duration of queued files as a formatted string, or '' if unknown."""
        known = [self.file_durations[p] for p in self.file_paths if self.file_durations.get(p)]
        if not known:
            return ""
        total_sec = sum(known)
        suffix = "" if len(known) == len(self.file_paths) else "+"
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
        known = [self.file_durations[p] for p in self.file_paths if self.file_durations.get(p)]
        if not known:
            return ""
        total_sec = sum(known)
        selected_formats = [fmt for fmt, var in self.format_vars.items() if var.get()]
        if not selected_formats:
            return ""
        bytes_total = sum(BYTES_PER_SEC.get(f, 20) * total_sec for f in selected_formats)
        # Built from the same partially-probed durations as _batch_duration_str,
        # so it carries the same "+" marker rather than looking authoritative.
        suffix = "" if len(known) == len(self.file_paths) else "+"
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

        if opts.backend == "openai-whisper" and not ffmpeg_available():
            messagebox.showwarning(
                "FFmpeg not found",
                "openai-whisper usually needs FFmpeg available in PATH.\n\nYou can still continue, but this backend may fail until FFmpeg is installed.",

                parent=self)

        return opts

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

    def _show_done_controls(self, has_failures: bool = False) -> None:
        """Show post-completion controls."""
        if has_failures and not self._done_controls.winfo_manager():
            self._done_controls.pack(side="left", padx=(16, 0))
        elif not has_failures and self._done_controls.winfo_manager():
            self._done_controls.pack_forget()

    def _hide_done_controls(self) -> None:
        """Hide post-completion controls."""
        if self._done_controls.winfo_manager():
            self._done_controls.pack_forget()

    def set_controls_running(self, is_running: bool) -> None:
        if is_running:
            self._show_run_controls()
            self._hide_done_controls()
            self._set_button_enabled(self.pause_button, True)
            self._set_button_enabled(self.resume_button, False)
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
            # An already-open settings window would keep accepting edits that
            # this run has no way to honour.
            if self._adv_dialog.winfo_viewable():
                self._adv_dialog.withdraw()
        else:
            self._hide_run_controls()
            self._stop_pause_blink()
            self._sleep_inhibitor.release()
            # Restore settings panel in the footer area
            if not self._settings_container.winfo_manager():
                self._settings_container.pack(fill="x", in_=self._footer_frame)
            has_failures = bool(self.file_errors)
            self._show_done_controls(has_failures)
            self._set_run_locked(False)
            # worker_finished: like the banner call below, this branch runs
            # from the terminal-event handlers, where the thread may still be
            # tearing down; the release answers to the flag just cleared.
            self._check_readiness(worker_finished=True)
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
        self._batch_wall_start = time.time()
        self._file_paused_starts.clear()
        self._current_file_pct = 0.0
        self._current_file_idx = 0
        self._current_file_total = queued_count
        # Fixed here, not read live: a checkbox toggled mid-run must not
        # redraw the pass already under way.
        self._run_diarize = bool(opts.diarize)
        self._hide_result_card()
        self._show_run_card()
        self._set_run_bar_split(self._run_diarize)
        self._run_pct_var.set("0%")
        self._speaker_progress["value"] = 0
        self._show_run_paused(False)
        self.set_controls_running(True)
        # Everything from here to worker_thread.start() runs with the
        # controls already locked. An exception in it is caught by the
        # global handler, which keeps the app alive — so without this the
        # lock would latch on with no worker to release it and every
        # locked control would stay dead until restart.
        try:
            # Hide entire settings panel during transcription
            if self._settings_container.winfo_manager():
                self._settings_container.pack_forget()
            self._apply_app_state("running", idx=0, total=queued_count, filename="loading model…")
            # Indeterminate progress during model loading
            self.current_progress.config(mode="indeterminate")
            self.current_progress.start(20)
            self.overall_progress["value"] = 0
            self.overall_progress["maximum"] = max(1, queued_count)
            self.job_status_var.set("Starting…")
            self.current_file_var.set("Preparing…")
            self.current_phase_var.set("Loading model")
            self._current_lang = ""
            self._last_file_speed = None
            self._last_file_eta = None
            self._last_file_eta_s = None
            self._last_file_elapsed_s = 0.0
            self._last_batch_speed = None
            self._last_batch_eta_s = None
            self._last_job_wall = 0.0
            self._last_finished_file_path = None
            self._segments_done = 0
            self._words_transcribed = 0
            self._current_file_path = None
            self._refresh_breathing_lines()
            self._reset_preview()
            # Auto-switch to preview tab when transcription starts
            self._detail_notebook.select(0)
            # Structured log: new run
            self._log_run_id += 1
            self._log_current_phase = "setup"
            self._log_current_file = None
            self._activity_files_done = 0
            self._activity_files_failed = 0
            self._activity_files_total = queued_count
            self._activity_setup_node = ""
            self._activity_files_node = ""
            self._activity_file_nodes = {}
            self._activity_results_node = ""
            # Create activity tree groups for this run
            if hasattr(self, "_activity_tree"):
                self._activity_begin_run(queued_count)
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
            # Detect device info and start tickers
            self._detect_device_info()
            self._start_elapsed_ticker()
            self._refresh_vram()

            # The session resets the flags, the pause clock and the run
            # counters, then starts the guarded worker thread.
            self._session.start(opts)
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
        self._set_button_enabled(self.pause_button, False)
        self._set_button_enabled(self.resume_button, True)
        self.job_status_var.set("Pause requested. Will pause at the next safe point.")
        self.log("Pause requested.")
        self._start_pause_blink()

    def resume_processing(self) -> None:
        if not (self.worker_thread and self.worker_thread.is_alive()):
            return
        self._session.resume()
        self._set_button_enabled(self.pause_button, True)
        self._set_button_enabled(self.resume_button, False)
        self.job_status_var.set("Resuming…")
        self._stop_pause_blink()
        self.log("Resume requested.")

    def _start_pause_blink(self) -> None:
        """Begin blinking '[Paused]' in the title bar for visual pause feedback."""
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
        """Stop the pause blink and restore normal title."""
        if hasattr(self, "_pause_blink_id") and self._pause_blink_id:
            self.after_cancel(self._pause_blink_id)
            self._pause_blink_id = None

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
        self._refresh_breathing_lines()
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
        self._set_button_enabled(self.pause_button, False)
        self._set_button_enabled(self.resume_button, False)
        self.job_status_var.set("Will stop after the current file.")
        self.log("Stop requested. The app will stop after the current file finishes.")

    def request_cancel_now(self) -> None:
        if not (self.worker_thread and self.worker_thread.is_alive()):
            return
        self._session.cancel()
        self._stop_pause_blink()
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
                self.record_button.pack(side="left", padx=(0, 8))
        else:
            # Stop any active recording
            if self._recording_active():
                self._stop_recording()
            # Hide the dictation pane if visible, restore the plan card
            if self._recording_panel.winfo_manager():
                self._recording_panel.pack_forget()
                if not self._run_details_frame.winfo_manager():
                    self._show_plan_card()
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
            self._set_recording_locked(False)
            raise

    def _show_recording_panel(self) -> None:
        """Bring the dictation pane to the front of the right-hand panel."""
        self._hide_plan_card()
        if self._run_details_frame.winfo_manager():
            self._run_details_frame.pack_forget()
        if not self._recording_panel.winfo_manager():
            self._recording_panel.pack(fill="both", expand=True)

    def _set_recording_locked(self, locked: bool) -> None:
        """Freeze/unfreeze every control that must not be used while dictating.

        The one owner of that question, so a control added later has somewhere
        to join instead of deciding for itself.

        "Identify speakers" is cleared as well as disabled: dictation
        transcribes the microphone directly and carries no speaker pass, so a
        ticked box there promises something the feature cannot do. The user's
        own setting is put back when dictation ends, and save_config_from_ui
        persists the held value, so quitting mid-dictation keeps the preference.

        The flag is raised before the box is cleared: that write fires the
        readiness trace, and _check_readiness would otherwise re-enable the
        Start button this call had just frozen.
        """
        self._recording_locked = locked
        if locked:
            self._set_button_enabled(self.start_button, False)
        if self.diarize_check is not None:
            if locked:
                if self._diarize_before_recording is None:
                    self._diarize_before_recording = self.diarize_var.get()
                self.diarize_var.set(False)
                self.diarize_check.configure(state="disabled")
            else:
                if self._diarize_before_recording is not None:
                    self.diarize_var.set(self._diarize_before_recording)
                    self._diarize_before_recording = None
                self.diarize_check.configure(state="normal")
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
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
            title="Save recording text",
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
        """Switch current-file bar back to determinate if it's pulsing."""
        if str(self.current_progress.cget("mode")) == "indeterminate":
            self._cancel_progress_anim(self.current_progress)
            self.current_progress.stop()
            self.current_progress.config(mode="determinate", maximum=100, value=0)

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

    # --- Breathing line compose & refresh ---

    def _compose_file_breathing(self) -> tuple:
        """Return (text, foreground_color) for the file card breathing line."""
        phase = self.current_phase_var.get()

        if phase in ("Loading model", "Loading model\u2026"):
            return ("Loading model\u2026", self.CLR_IDLE_FG)
        if phase.startswith("Downloading") or phase.startswith("Download"):
            return (phase, self.CLR_RUNNING_FG)
        if phase == "Paused":
            elapsed = self._get_file_elapsed_str()
            return (f"Paused \u00b7 {elapsed} elapsed", self.CLR_PAUSED_FG)
        if phase == "Finished":
            elapsed = self._get_file_elapsed_str()
            speed = self._last_file_speed
            parts = [f"{elapsed} real time"]
            if speed and speed > 0:
                parts.append(f"{speed:.1f}x speed")
            return (" \u00b7 ".join(parts), self.CLR_SUCCESS_FG)
        if phase == "Failed":
            elapsed = self._get_file_elapsed_str()
            return (f"Failed after {elapsed} \u2014 see log", self.CLR_ERROR_FG)
        if phase in ("Cancelled", "Stopped"):
            elapsed = self._get_file_elapsed_str()
            return (f"{phase} after {elapsed}", self.CLR_WARNING_FG)

        # Transcribing — progressive reveal
        elapsed_s = self._last_file_elapsed_s
        speed = self._last_file_speed
        eta = self._last_file_eta

        # Before we have reliable metrics, show phase name
        if elapsed_s < 3 or not speed or speed <= 0 or not eta:
            # Use the actual phase if it's informative (e.g., "Converting",
            # "Starting"), otherwise default to "Transcribing"
            label = phase if phase and phase not in ("--", "Running") else "Transcribing"
            return (label, self.CLR_RUNNING_FG)

        return (f"{eta} left \u00b7 {speed:.1f}x speed", self.CLR_RUNNING_FG)

    def _compose_batch_identity(self) -> str:
        """Return text for the batch card identity label."""
        phase = self.current_phase_var.get()
        done = self._activity_files_done
        failed = self._activity_files_failed
        total = self._activity_files_total
        audio_str = format_hms(self._batch_audio_done) if self._batch_audio_done > 0 else ""

        if phase in ("Finished", "Cancelled", "Stopped", "Failed"):
            if failed > 0:
                base = f"{done} done, {failed} failed"
            else:
                base = plural(done, "file")
            return f"{base} \u00b7 {audio_str} audio" if audio_str else base

        # Running / loading
        lang = self._current_lang
        if total == 1:
            base = "1 file"
        else:
            base = f"{done} of {total} files"
        return f"{base} \u00b7 {lang}" if lang else base

    def _compose_batch_breathing(self) -> tuple:
        """Return (text, foreground_color) for the batch card breathing line."""
        phase = self.current_phase_var.get()

        if phase in ("Loading model", "Loading model\u2026"):
            return ("Loading model\u2026", self.CLR_IDLE_FG)
        if phase.startswith("Downloading") or phase.startswith("Download"):
            return ("Downloading model\u2026", self.CLR_RUNNING_FG)
        if phase == "Paused":
            return ("Paused", self.CLR_PAUSED_FG)
        if phase in ("Finished", "Failed"):
            wall = self._elapsed(self._batch_wall_start)
            # Use the stored job wall time if available (more accurate post-completion)
            if self._last_job_wall > 0:
                wall = self._last_job_wall
            speed = self._last_batch_speed
            parts = [f"{format_hms(wall)} real time"]
            if speed and speed > 0:
                parts.append(f"{speed:.1f}x speed")
            color = self.CLR_SUCCESS_FG if phase == "Finished" else self.CLR_ERROR_FG
            if self._activity_files_failed > 0 and phase == "Finished":
                color = self.CLR_ERROR_FG
            return (" \u00b7 ".join(parts), color)
        if phase in ("Cancelled", "Stopped"):
            wall = self._elapsed(self._batch_wall_start)
            if self._last_job_wall > 0:
                wall = self._last_job_wall
            return (f"{phase} after {format_hms(wall)} real time", self.CLR_WARNING_FG)

        # Transcribing
        speed = self._last_batch_speed
        eta_s = self._last_batch_eta_s
        if not speed or speed <= 0 or eta_s is None:
            return ("Transcribing\u2026", self.CLR_RUNNING_FG)

        return (f"{format_hms(eta_s)} left \u00b7 {speed:.1f}x speed", self.CLR_RUNNING_FG)

    def _compose_file_tooltip(self) -> str:
        """Build multi-line tooltip for the file card.

        Field order: audio duration, elapsed/real time, ETA, speed, language,
        segments+words. Consistent with batch tooltip (context first, time,
        speed).
        """
        phase = self.current_phase_var.get()
        lines = []

        # Audio duration (use current or last-known file)
        file_path = self._current_file_path or self._last_finished_file_path
        if file_path:
            dur = self.file_durations.get(file_path)
            if dur and dur > 0:
                lines.append(f"Audio: {format_hms(dur)}")

        # Elapsed / Real time
        elapsed = self._get_file_elapsed_str()
        if phase in ("Finished", "Cancelled", "Stopped", "Failed"):
            lines.append(f"Real time: {elapsed}")
        else:
            lines.append(f"Elapsed: {elapsed}")
            eta = self._last_file_eta
            if eta:
                lines.append(f"ETA: {eta}")

        # Speed
        speed = self._last_file_speed
        if speed and speed > 0:
            lines.append(f"Speed: {speed:.1f}x")

        # Language
        if self._current_lang:
            lines.append(f"Language: {self._current_lang}")

        # Segments & words
        if self._segments_done > 0 or self._words_transcribed > 0:
            lines.append(f"Segments: {self._segments_done} \u00b7 Words: {self._words_transcribed}")

        return "\n".join(lines) if lines else ""

    def _compose_batch_tooltip(self) -> str:
        """Build multi-line tooltip for the batch card.

        Field order: files, audio, real time, speed. Consistent with
        file tooltip (context first, time, speed).
        """
        done = self._activity_files_done
        failed = self._activity_files_failed
        total = self._activity_files_total
        lines = []

        phase = self.current_phase_var.get()

        # Files
        if phase in ("Finished", "Cancelled", "Stopped", "Failed"):
            lines.append(f"Files: {done} done, {failed} failed")
        else:
            lines.append(f"Files: {done} of {total} ({failed} failed)")

        # Audio — use _batch_audio_done (excludes in-progress partial) for
        # post-completion accuracy; include current partial during a run.
        if phase in ("Finished", "Cancelled", "Stopped", "Failed"):
            audio_done = self._batch_audio_done
            if audio_done > 0:
                lines.append(f"Total audio: {format_hms(audio_done)}")
        else:
            audio_done = self._batch_audio_done + getattr(self, "_batch_audio_done_current", 0.0)
            audio_total_s = self._run_audio_total()
            if audio_total_s > 0:
                lines.append(f"Audio: {format_hms(audio_done)} of {format_hms(audio_total_s)}")
            elif audio_done > 0:
                lines.append(f"Audio: {format_hms(audio_done)}")

        # Real time
        wall = self._elapsed(self._batch_wall_start)
        if self._last_job_wall > 0 and phase in ("Finished", "Cancelled", "Stopped", "Failed"):
            wall = self._last_job_wall
        if wall > 0:
            lines.append(f"Real time: {format_hms(wall)}")

        # Speed
        speed = self._last_batch_speed
        if speed and speed > 0:
            lines.append(f"Speed: {speed:.1f}x")

        return "\n".join(lines) if lines else ""

    def _get_file_elapsed_str(self) -> str:
        """Return formatted elapsed time for the current file."""
        if self._current_file_path and self._current_file_path in self._file_wall_starts:
            elapsed = self._file_elapsed(self._current_file_path)
            return format_hms(elapsed)
        # Post-completion: use last stored elapsed
        if self._last_file_elapsed_s > 0:
            return format_hms(self._last_file_elapsed_s)
        return "--:--"

    def _refresh_breathing_lines(self) -> None:
        """Recompute the composed status lines for whoever reads them."""
        text, _color = self._compose_file_breathing()
        self.file_breathing_var.set(text)
        self.batch_identity_var.set(self._compose_batch_identity())
        text, _color = self._compose_batch_breathing()
        self.batch_breathing_var.set(text)

    def _update_batch_eta(self) -> None:
        """Recompute batch-level ETA from cumulative audio processed vs wall time."""
        wall_elapsed = self._elapsed(self._batch_wall_start)
        # Include both completed files and the in-progress file's contribution
        audio_done = self._batch_audio_done + getattr(self, "_batch_audio_done_current", 0.0)
        # Warm-up gate: during model load, wall time grows while audio_done
        # stays ~0, so the speed sample explodes into absurd estimates
        # ("~57424:19:04"). Publish nothing until the sample is trustworthy.
        if wall_elapsed < 10.0 or audio_done < 3.0:
            self._last_batch_speed = None
            self._last_batch_eta_s = None
            return
        batch_speed = audio_done / wall_elapsed  # audio-sec per wall-sec
        self._last_batch_speed = batch_speed
        remaining_audio = max(0, self._run_audio_total() - audio_done)
        if batch_speed > 0:
            self._last_batch_eta_s = remaining_audio / batch_speed
        else:
            self._last_batch_eta_s = None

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
        self.after(120, self.process_event_queue)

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
            self.file_durations[path_str] = dur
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
            self.job_status_var.set(presenter.job_status_line(
                payload["code"], idx=payload.get("idx"),
                total=payload.get("total"), name=payload.get("name"),
                retry=payload.get("retry", False)))
        elif kind == "download_start":
            repo = payload.get("repo_id", "")
            self.job_status_var.set(f"Downloading model: {repo}")
            self.current_phase_var.set("Downloading model\u2026")
            self.current_file_var.set(repo)
            self._show_stats()
            self.current_progress.config(mode="indeterminate")
            self.current_progress.start(20)
            self._update_banner("running", f"Downloading {repo}\u2026")
            self._refresh_breathing_lines()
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
                # Show download progress in status bar. The label is bound to
                # device_info_var via textvariable, which overrides any direct
                # .config(text=...); drive the var so the line actually appears.
                self.device_info_var.set(
                    f"Downloading model: {pct:.0f}% ({mb_done:.0f}/{mb_total:.0f} MB)")
            self._refresh_breathing_lines()
        elif kind == "download_done":
            self._ensure_determinate_progress()
            self._cancel_progress_anim(self.current_progress)
            self.current_progress["value"] = 100
            self.current_phase_var.set("Download complete. Loading model\u2026")
            self.job_status_var.set("Loading model\u2026")
            # Restore status bar device info
            self._detect_device_info()
            self._refresh_breathing_lines()
        elif kind == "current_file":
            self.current_file_var.set(bidi_name(payload.get("name", "--")))
            phase = payload.get("phase", "")
            phase_text = presenter.phase_label(phase) if phase else "--"
            self.current_phase_var.set(phase_text)
            if payload.get("language"):
                self._current_lang = payload["language"]
            if phase == "identifying_speakers":
                # This phase precedes transcription, so nothing has reached the
                # preview yet. Say what is happening rather than show a blank.
                self._set_preview_placeholder(phase_text)
            # A blocking phase (openai-whisper) pulses the bar
            if phase == "transcribing_openai":
                if str(self.current_progress.cget("mode")) != "indeterminate":
                    self.current_progress.config(mode="indeterminate")
                    self.current_progress.start(20)
            self._refresh_breathing_lines()
        elif kind == "current_progress":
            self._ensure_determinate_progress()
            percent = max(0.0, min(100.0, float(payload.get("percent", 0.0))))
            self._smooth_set_progress(self.current_progress, percent)
            self._current_file_pct = percent
            self.current_phase_var.set(
                presenter.phase_label(payload["phase"])
                if payload.get("phase") else self.current_phase_var.get())
            # Store typed values for breathing line compose
            speed = payload.get("speed")
            self._last_file_speed = float(speed) if isinstance(speed, (int, float)) and speed > 0 else None
            eta_val = payload.get("eta")
            self._last_file_eta_s = eta_val if eta_val is not None else None
            self._last_file_eta = format_hms(eta_val) if eta_val is not None else None
            elapsed_val = payload.get("elapsed")
            if isinstance(elapsed_val, (int, float)):
                self._last_file_elapsed_s = float(elapsed_val)
            processed = payload.get("processed_seconds")
            total_sec = payload.get("total_seconds")
            self._render_run_progress(payload)
            self._refresh_run_details()
            # Update title with per-file percent
            self._apply_app_state("running",
                                  idx=self._current_file_idx,
                                  total=self._current_file_total,
                                  filename=self.current_file_var.get(),
                                  file_pct=percent)
            # Update batch ETA: current file's contribution
            if processed is not None and total_sec is not None and total_sec > 0:
                self._batch_audio_done_current = float(processed)
                self._update_batch_eta()
            self._refresh_breathing_lines()
        elif kind == "overall_progress":
            self._smooth_set_progress(self.overall_progress, float(payload.get("value", 0)))
            # No args: rescan the tree for truth. The worker's payload counts
            # are per-run, so on Continue/retry runs they mixed with the
            # whole-session totals shown everywhere else.
            self.update_overall_summary()
        elif kind == "file_started":
            self._ensure_determinate_progress()
            path_str = payload["path"]
            self._current_file_path = path_str
            self._log_current_file = path_str
            self._log_current_phase = "file"
            self._activity_on_file_started(path_str, payload["name"])
            self._file_wall_starts[path_str] = time.time()
            self._file_paused_starts[path_str] = self._paused_now()
            self._queue.mark_started(path_str)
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
            self._current_file_idx = payload.get("idx", 0)
            self._current_file_total = payload.get("total", 0)
            self._batch_audio_done_current = 0.0
            # Reset per-file state for breathing line
            self._last_file_speed = None
            self._last_file_eta = None
            self._last_file_eta_s = None
            self._last_file_elapsed_s = 0.0
            self._segments_done = 0
            self._words_transcribed = 0
            self._reset_preview()
            self._apply_app_state("running",
                                  idx=payload.get("idx", 0),
                                  total=payload.get("total", 0),
                                  filename=payload.get("name", ""))
            self._refresh_breathing_lines()
        elif kind == "preview":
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
            self._activity_on_file_finished(path_str)
            self._log_current_file = None
            # The transcripts this file produced, so its row can show them.
            self.file_outputs[path_str] = list(payload.get("outputs") or [])
            self.set_tree_row(path_str, status=DONE)
            self._cancel_progress_anim(self.current_progress)
            self.current_progress["value"] = 100
            self._current_file_pct = 100.0
            language = payload.get("language")
            if language:
                self._current_lang = language
            # Accumulate audio seconds for batch ETA
            file_audio = payload.get("audio_seconds", 0.0)
            if file_audio and file_audio > 0:
                self._batch_audio_done += file_audio
                self._batch_audio_done_current = 0.0
                self._update_batch_eta()
        elif kind == "file_failed":
            path_str = payload["path"]
            self._activity_on_file_failed(path_str, payload.get("error_message", ""),
                                          status=payload.get("status", FAILED))
            self._log_current_file = None
            error_msg = payload.get("error_message", "")
            if error_msg:
                self.file_errors[path_str] = error_msg
            self.set_tree_row(path_str, status=payload.get("status", FAILED))
        elif kind == "paused":
            # The session's clock already recorded the pause on its way here;
            # this branch owns only the display.
            self.current_phase_var.set("Paused")
            self._show_run_paused(True)
            self._taskbar.set_state(TaskbarProgress.TBPF_PAUSED)
            self._update_banner("paused", "Paused \u2014 waiting to resume\u2026")
            self._refresh_breathing_lines()
        elif kind == "resumed":
            if self.pause_event.is_set() and self.current_phase_var.get() == "Paused":
                self.current_phase_var.set("Running")
                self._show_run_paused(False)
                self._taskbar.set_state(TaskbarProgress.TBPF_NORMAL)
                self._update_banner("running", "Resumed")
                self._refresh_breathing_lines()
        elif kind == "done":
            self._log_current_phase = "results"
            self._log_current_file = None
            self._ensure_determinate_progress()
            # Restore the status-bar device line in case a download_progress
            # overwrote it and the run ended before download_done (e.g. a
            # cancelled weights download) — mirrors the failed/fatal handlers.
            self._detect_device_info()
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
            self._refresh_breathing_lines()
            self.update_overall_summary()
            self._show_result_card(
                done_n, self._failed_paths(),
                ended_early=bool(payload.get("cancelled")
                                 or payload.get("stopped")))
            self._show_plan_card()
            self._apply_app_state("complete",
                                  message=msg,
                                  done=done_n,
                                  failed=failed_n,
                                  wall_seconds=wall_seconds,
                                  cancelled=payload.get("cancelled", False),
                                  stopped=payload.get("stopped", False))
            # Activity tree: results node (summary already in the tree label)
            self._activity_on_results(
                wall_seconds, done_n, failed_n,
                cancelled=payload.get("cancelled", False),
                stopped=payload.get("stopped", False))
            # Log completion to raw view only (activity tree already has the Results summary)
            self.log(msg, phase="results", raw_only=True)
            # Reset phase context so subsequent user actions don't nest under Results
            self._log_current_phase = "user"
        elif kind == "failed":
            self._ensure_determinate_progress()
            self._stop_elapsed_ticker()
            self._stop_vram_ticker()
            self._current_file_path = None
            self.set_controls_running(False)
            wall_seconds = self._elapsed(self._job_wall_start)
            self.job_status_var.set("Failed.")
            self.current_phase_var.set("Failed")
            self._last_job_wall = wall_seconds
            self._refresh_breathing_lines()
            self.update_overall_summary()
            # A failure mid-download leaves "Downloading model: N%" in the
            # status bar (only download_done restores it) — re-detect now.
            self._detect_device_info()
            self._apply_app_state("failed",
                                  message=f"Transcription failed: {payload['message']}",
                                  wall_seconds=wall_seconds)
            # Auto-switch to log tab on fatal failure, show raw view for traceback
            self._detail_notebook.select(1)
            self._switch_log_view("raw")
            self.log(f"Transcription failed: {payload['message']}")
        elif kind == "fatal_error":
            # The worker thread crashed with an unhandled exception. Without this
            # branch the event is silently dropped: controls stay in the running
            # state forever and the sleep inhibitor is never released. Recover the
            # UI exactly like a fatal 'failed' run.
            self._ensure_determinate_progress()
            self._stop_elapsed_ticker()
            self._stop_vram_ticker()
            self._current_file_path = None
            self.set_controls_running(False)
            wall_seconds = self._elapsed(self._job_wall_start)
            self.job_status_var.set("Failed.")
            self.current_phase_var.set("Failed")
            self._last_job_wall = wall_seconds
            self._refresh_breathing_lines()
            self.update_overall_summary()
            self._detect_device_info()
            msg = payload.get("message", "Unexpected internal error.")
            self._apply_app_state("failed", message=msg, wall_seconds=wall_seconds)
            self._detail_notebook.select(1)
            self._switch_log_view("raw")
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
                self._rec_text.insert(
                    "end", self._bidi_display(text, tag == "rtl") + "\n", tag)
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
            msg = payload.get("message", "Unknown error")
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
            if self.record_button:
                colors = self._BTN_STYLES["secondary"]
                self.record_button.configure(
                    text="  Record  ",
                    background=colors["bg"],
                    foreground=colors["fg"],
                    activebackground=colors["press_bg"],
                )
                self.record_button._btn_colors = colors
                self._set_button_enabled(self.record_button, True)
            # rec_stopped also arrives when a session ends on its own, with
            # no call to _stop_recording to clear the reference. Drop it here
            # so the next Record builds a fresh recorder.
            self._recorder = None
            self._set_recording_locked(False)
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
                "the first file's location — or choose one in the settings row.",
                parent=self)
            return
        p = Path(path)
        if not p.exists():
            messagebox.showerror("Folder not found", "Output folder does not exist.", parent=self)
            return
        try:
            _open_path(p)
        except Exception:
            logger.debug("Could not open folder %s", p, exc_info=True)
            messagebox.showerror(
                "Could not open the output folder",
                "HebrewScribe could not hand this folder to the file manager. "
                "The transcripts are here:\n\n"
                f"{p}",
                parent=self)

    def _record_log(self, message: str, level: str = "info",
                    phase: Optional[str] = None, file_path: Optional[str] = None,
                    raw_only: bool = False) -> LogEntry:
        """Create a LogEntry and append it to the structured log.

        If phase is None, auto-classify from message content.
        Returns the created entry.
        """
        now = time.time()
        time_str = time.strftime("%H:%M:%S")

        # Auto-detect level from content if not explicitly set. Match only the
        # message head (text before the first colon, quoted spans removed):
        # worker templates put filenames after a colon ("Transcribing: <name>"),
        # and a filename that happens to contain "error"/"failed" must not turn
        # the line red or force-expand its activity node.
        if level == "info":
            head = re.sub(r"'[^']*'", "", message).split(":", 1)[0].lower()
            if "error" in head or "failed" in head or "traceback" in head:
                level = "error"
            elif "warning" in head or "warn" in head:
                level = "warning"

        # Auto-classify phase if not provided
        if phase is None:
            phase, auto_raw = _classify_log_phase(message, self._log_current_phase)
            if auto_raw:
                raw_only = True

        entry = LogEntry(
            timestamp=now,
            time_str=time_str,
            message=message.rstrip(),
            level=level,
            phase=phase,
            run_id=self._log_run_id,
            file_path=file_path or self._log_current_file,
            raw_only=raw_only,
        )
        self._log_entries.append(entry)

        # Update activity tree (if widget exists and entry is visible)
        if hasattr(self, "_activity_tree") and not raw_only:
            self._activity_insert(entry)

        return entry

    def log(self, message: str, level: str = "info",
            phase: Optional[str] = None, file_path: Optional[str] = None,
            raw_only: bool = False) -> None:
        """Write a message to both the raw log text and the structured log."""
        entry = self._record_log(message, level=level, phase=phase,
                                 file_path=file_path, raw_only=raw_only)
        # Always write to raw log
        self.log_text.insert("end", f"[{entry.time_str}] {entry.message}\n", entry.level)
        self.log_text.see("end")

    # --- Log view switching ---

    def _switch_log_view(self, view: str) -> None:
        """Toggle between 'activity' (structured) and 'raw' (flat text) log views."""
        self._activity_log_view = view
        if view == "activity":
            self._log_raw_frame.pack_forget()
            self._log_activity_frame.pack(fill="both", expand=True)
            # Visual toggle state
            self._log_activity_btn.configure(state="disabled")
            self._log_raw_btn.configure(state="normal")
        else:
            self._log_activity_frame.pack_forget()
            self._log_raw_frame.pack(fill="both", expand=True)
            self._log_raw_btn.configure(state="disabled")
            self._log_activity_btn.configure(state="normal")

    # --- Activity tree management ---

    def _activity_begin_run(self, file_count: int) -> None:
        """Create the Setup and Files group nodes for a new transcription run."""
        tree = self._activity_tree
        run_label = f"Run {self._log_run_id}" if self._log_run_id > 1 else ""

        # Setup group (collapsed by default)
        setup_text = "Setup" + (f" ({run_label})" if run_label else "")
        self._activity_setup_node = tree.insert(
            "", "end", text=setup_text,
            values=("", ""),
            tags=("group_setup",), open=False)

        # Files group (expanded)
        files_text = f"Files \u2014 0/{file_count}"
        self._activity_files_node = tree.insert(
            "", "end", text=files_text,
            values=("", ""),
            tags=("group_files",), open=True)

    def _activity_insert(self, entry: LogEntry) -> None:
        """Insert a LogEntry into the activity tree at the appropriate location."""
        tree = self._activity_tree
        if not tree.winfo_exists():
            return

        msg = entry.message
        ts = entry.time_str

        if entry.phase == "setup":
            # Nest under Setup group
            if self._activity_setup_node:
                # Shorten model paths for display
                display_msg = self._shorten_log_message(msg)
                tree.insert(self._activity_setup_node, "end",
                            text=f"  {display_msg}",
                            values=("", ts),
                            tags=("detail",))
                # Update Setup summary from key messages
                self._activity_update_setup_summary(msg)
            return

        if entry.phase == "file":
            # If this is a "Transcribing:" message, the file node was already
            # created by _activity_on_file_started. Nest detail under it.
            if entry.file_path and entry.file_path in self._activity_file_nodes:
                display_msg = self._shorten_log_message(msg)
                tag = "error_detail" if entry.level == "error" else "detail"
                tree.insert(self._activity_file_nodes[entry.file_path], "end",
                            text=f"  {display_msg}",
                            values=("", ts),
                            tags=(tag,))
                # Auto-expand file node on error
                if entry.level == "error":
                    tree.item(self._activity_file_nodes[entry.file_path], open=True)
            return

        if entry.phase == "results":
            # Create or update results node
            if not self._activity_results_node:
                self._activity_results_node = tree.insert(
                    "", "end", text=msg,
                    values=("", ts),
                    tags=("results",))
            else:
                # Append additional result lines (e.g., stats)
                tree.insert(self._activity_results_node, "end",
                            text=f"  {msg}",
                            values=("", ts),
                            tags=("detail",))
            tree.see(self._activity_results_node)
            return

        if entry.phase == "user":
            # Standalone user action (Added files, Pause, etc.)
            tree.insert("", "end",
                        text=msg,
                        values=("", ts),
                        tags=("user_action",))
            return

    @staticmethod
    def _activity_file_label(marker: str, name: str) -> str:
        """Render a file node's text.

        The one place the activity tree gives a name its bidi base, so every
        status shares one definition.
        """
        return f"  {marker} {bidi_name(name)}"

    def _activity_on_file_started(self, path_str: str, name: str) -> None:
        """Create a file node in the activity tree when a file starts processing."""
        if not hasattr(self, "_activity_tree") or not self._activity_files_node:
            return
        tree = self._activity_tree

        # Auto-collapse older file nodes (keep last 5 expanded)
        visible_file_nodes = list(self._activity_file_nodes.values())
        if len(visible_file_nodes) >= 5:
            for old_node in visible_file_nodes[:-4]:
                try:
                    tree.item(old_node, open=False)
                except tk.TclError:
                    pass

        node_id = tree.insert(
            self._activity_files_node, "end",
            text=self._activity_file_label("\u2022", name),
            values=("…", ""),
            tags=("file_running",), open=False)
        self._activity_file_nodes[path_str] = node_id
        tree.see(node_id)

    def _activity_on_file_finished(self, path_str: str) -> None:
        """Update a file node to show success with wall time."""
        if path_str not in self._activity_file_nodes:
            return
        tree = self._activity_tree
        node_id = self._activity_file_nodes[path_str]
        name = Path(path_str).name
        file_wall = self._file_elapsed(path_str)
        wall_str = format_hms(file_wall) if file_wall > 0 else "Done"

        tree.item(node_id, text=self._activity_file_label("\u2713", name),
                  values=(wall_str, ""),
                  tags=("file_ok",))

        self._activity_files_done += 1
        self._activity_update_files_summary()

    def _activity_on_file_failed(self, path_str: str, error_msg: str,
                                status: str = FAILED) -> None:
        """Update a file node to show failure/cancellation and expand on error."""
        if path_str not in self._activity_file_nodes:
            return
        tree = self._activity_tree
        node_id = self._activity_file_nodes[path_str]
        name = Path(path_str).name

        if status == CANCELLED:
            # Cancelled files get a neutral dash, not a failure X
            tree.item(node_id, text=self._activity_file_label("\u2014", name),
                      values=("\u2014", ""),
                      tags=("user_action",))
        else:
            # Show first line of error
            first_line = ""
            if error_msg:
                first_line = shorten(error_msg.split("\n")[0], 80)
            tree.item(node_id, text=self._activity_file_label("\u2717", name),
                      values=("", ""),
                      tags=("file_fail",))
            if first_line:
                tree.insert(node_id, "end",
                            text=f"    {first_line}",
                            values=("", ""),
                            tags=("error_detail",))
                tree.item(node_id, open=True)

        self._activity_files_failed += 1
        self._activity_update_files_summary()

    def _activity_update_files_summary(self) -> None:
        """Update the 'Files' group node summary text."""
        if not self._activity_files_node:
            return
        done = self._activity_files_done
        failed = self._activity_files_failed
        total = self._activity_files_total
        parts = []
        if done > 0:
            parts.append(f"{done} done")
        if failed > 0:
            parts.append(f"{failed} failed")
        in_progress = total - done - failed
        if in_progress > 0 and (done > 0 or failed > 0):
            parts.append(f"{in_progress} queued")
        summary = ", ".join(parts) if parts else f"0/{total}"
        if not parts:
            summary = f"0/{total}"
        else:
            summary = f"{done + failed}/{total} \u2014 " + ", ".join(parts)
        self._activity_tree.item(self._activity_files_node,
                                 text=f"Files \u2014 {summary}")

    def _activity_update_setup_summary(self, msg: str) -> None:
        """Update the Setup group summary from model load messages."""
        if not self._activity_setup_node:
            return
        low = msg.lower()
        # Extract model + device info for summary
        if low.startswith("model loaded on device:"):
            device = msg.split(":", 1)[1].strip()
            # Try to get model name from earlier entries
            model_name = ""
            for e in reversed(self._log_entries):
                if e.run_id == self._log_run_id and e.phase == "setup":
                    if "loading faster-whisper" in e.message.lower():
                        # Extract short model name
                        model_name = self._shorten_model_name(e.message)
                        break
                    elif "loading openai-whisper" in e.message.lower():
                        model_name = e.message.split(":", 1)[1].strip() if ":" in e.message else ""
                        break
            summary = f"Setup \u2014 {model_name} \u00b7 {device}" if model_name else f"Setup \u2014 {device}"
            self._activity_tree.item(self._activity_setup_node, text=summary)

    def _activity_on_results(self, wall_seconds: float, done_n: int, failed_n: int,
                             cancelled: bool = False, stopped: bool = False) -> None:
        """Create the Results node at the end of a run."""
        if not hasattr(self, "_activity_tree"):
            return
        tree = self._activity_tree

        if cancelled:
            label = f"Results \u2014 Cancelled ({done_n} done, {failed_n} failed)"
        elif stopped:
            label = f"Results \u2014 Stopped ({done_n} done, {failed_n} failed)"
        else:
            # Build a short summary for the tree label
            parts = [f"{done_n} done"]
            if failed_n > 0:
                parts.append(f"{failed_n} failed")
            if wall_seconds > 0:
                parts.append(f"{format_hms(wall_seconds)} real time")
                speed = self._batch_audio_done / wall_seconds if self._batch_audio_done > 0 else 0
                if speed > 0:
                    parts.append(f"{speed:.1f}x speed")
            summary = " \u00b7 ".join(parts)
            label = f"Results \u2014 {summary}"

        self._activity_results_node = tree.insert(
            "", "end", text=label,
            values=(format_hms(wall_seconds) if wall_seconds > 0 else "", time.strftime("%H:%M:%S")),
            tags=("results",))
        tree.see(self._activity_results_node)

    @staticmethod
    def _shorten_model_name(msg: str) -> str:
        """Extract a short model name from a 'Loading ...' log message."""
        # "Loading faster-whisper model: C:\Users\...\models--Systran--faster-distil-whisper-large-v3\..."
        # or "Loading faster-whisper model: Systran/faster-distil-whisper-large-v3"
        if ":" not in msg:
            return ""
        spec = msg.split(":", 1)[1].strip()
        # Hub IDs are short: "org/name" (1 slash, not absolute, no backslash)
        if spec.count("/") == 1 and not Path(spec).is_absolute() and "\\" not in spec and len(spec) < 80:
            return spec
        # Long path — extract the model directory name
        if len(spec) > 60 or os.sep in spec or "\\" in spec:
            p = Path(spec)
            for part in p.parts:
                if part.startswith("models--"):
                    return part.replace("models--", "").replace("--", "/", 1)
            return p.name
        return spec

    @staticmethod
    def _shorten_log_message(msg: str) -> str:
        """Shorten filesystem paths in a log message for display."""
        # Replace any path-like string (>40 chars with path separators) with filename
        # Common patterns: "Transcribing: C:\long\path\file.wav" -> "Transcribing: file.wav"
        #                  "Loading faster-whisper model: C:\long\..." -> "Loading model: distil-large-v3"
        if ":" in msg:
            prefix, rest = msg.split(":", 1)
            rest = rest.strip()
            # Only shorten if it looks like an actual filesystem path (long, with separators)
            # Hub IDs like "Systran/name" are short and should NOT be shortened
            is_long_path = len(rest) > 40 and (
                ("\\" in rest and rest.count("\\") > 1)
                or ("/" in rest and rest.count("/") > 1)
            )
            if is_long_path:
                p = Path(rest)
                # For model paths, try to extract friendly name
                if "models--" in rest:
                    for part in p.parts:
                        if part.startswith("models--"):
                            short = part.replace("models--", "").replace("--", "/", 1)
                            return f"{prefix}: {short}"
                return f"{prefix}: {bidi_name(p.name)}"
        return msg

    def _activity_show_context_menu(self, event) -> None:
        """Show the activity tree context menu."""
        try:
            self._activity_menu.tk_popup(event.x_root, event.y_root)
        finally:
            self._activity_menu.grab_release()

    def _activity_expand_all(self) -> None:
        """Expand all nodes in the activity tree."""
        for item in self._activity_tree.get_children():
            self._activity_tree.item(item, open=True)
            for child in self._activity_tree.get_children(item):
                self._activity_tree.item(child, open=True)

    def _activity_collapse_all(self) -> None:
        """Collapse all nodes in the activity tree."""
        for item in self._activity_tree.get_children():
            self._activity_tree.item(item, open=False)
            for child in self._activity_tree.get_children(item):
                self._activity_tree.item(child, open=False)

    def _activity_copy_all(self) -> None:
        """Copy the entire activity tree content to clipboard as indented text."""
        lines = []
        def _walk(node, depth=0):
            text = self._activity_tree.item(node, "text").strip()
            vals = self._activity_tree.item(node, "values")
            wall = vals[0] if vals and vals[0] else ""
            ts = vals[1] if vals and len(vals) > 1 and vals[1] else ""
            indent = "  " * depth
            parts = [f"{indent}{text}"]
            if wall:
                parts.append(f"  {wall}")
            if ts:
                parts.append(f"  [{ts}]")
            lines.append("".join(parts))
            for child in self._activity_tree.get_children(node):
                _walk(child, depth + 1)
        for top in self._activity_tree.get_children():
            _walk(top)
        if lines:
            self.clipboard_clear()
            self.clipboard_append("\n".join(lines))

    def _show_about_dialog(self) -> None:
        """Show a simple About dialog with app name, version, and author."""
        from hebrewscribe import __version__
        dlg = tk.Toplevel(self)
        dlg.title(f"About {APP_TITLE}")
        dlg.resizable(False, False)
        dlg.transient(self)
        dlg.grab_set()
        if self._icon_path:
            dlg.iconbitmap(self._icon_path)
        frame = ttk.Frame(dlg, padding=30)
        frame.pack(fill="both", expand=True)
        # App icon
        _icon_base = getattr(sys, '_MEIPASS', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        _icon_png = os.path.join(_icon_base, 'hebrewscribe', 'ui', 'icon-64.png')
        if not os.path.isfile(_icon_png):
            _icon_png = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'icon-64.png')
        if os.path.isfile(_icon_png):
            try:
                dlg._about_icon = tk.PhotoImage(file=_icon_png)  # prevent GC
                tk.Label(frame, image=dlg._about_icon).pack(pady=(0, 8))
            except Exception:
                pass
        ttk.Label(frame, text=APP_TITLE, font=(SYSTEM_FONT, _fs(18), "bold")).pack(pady=(0, 4))
        ttk.Label(frame, text=f"Version {__version__}",
                  font=self.FONT_LABEL, foreground=C.TEXT_MUTED).pack()
        ttk.Label(frame, text="by Yevgeniy Glider",
                  font=self.FONT_LABEL, foreground=C.TEXT_MUTED).pack(pady=(2, 0))
        # Homepage link
        _home_link = tk.Label(frame, text="yevgeniyglider.com/hebrewscribe",
                              font=(SYSTEM_FONT, _fs(9), "underline"),
                              foreground=C.ACCENT, cursor="hand2")
        _home_link.pack(pady=(2, 0))
        _home_link.bind("<Button-1>",
                        lambda e: __import__("webbrowser").open("https://yevgeniyglider.com/hebrewscribe/"))
        _home_link.bind("<Enter>", lambda e: _home_link.configure(foreground=C.ACCENT_PRESS))
        _home_link.bind("<Leave>", lambda e: _home_link.configure(foreground=C.ACCENT))
        ttk.Label(frame, text="Batch Hebrew speech-to-text using local Whisper models",
                  font=self.FONT_SMALL, foreground=C.TEXT_TERTIARY, justify="center").pack(pady=(12, 0))
        # License link
        def _open_license(event=None):
            base = getattr(sys, '_MEIPASS', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            path = os.path.join(base, 'LICENSE')
            if os.path.isfile(path):
                _open_path(path)
            else:
                __import__("webbrowser").open("https://github.com/yevgeniyglider/HebrewScribe/blob/main/LICENSE")
        _mit_link = tk.Label(frame, text="Free and open source (MIT)",
                             font=(SYSTEM_FONT, _fs(9), "underline"),
                             foreground=C.ACCENT, cursor="hand2")
        _mit_link.pack(pady=(6, 0))
        _mit_link.bind("<Button-1>", _open_license)
        _mit_link.bind("<Enter>", lambda e: _mit_link.configure(foreground=C.ACCENT_PRESS))
        _mit_link.bind("<Leave>", lambda e: _mit_link.configure(foreground=C.ACCENT))
        # Third-party licenses link
        def _open_licenses(event=None):
            # PyInstaller bundle: file is next to the exe
            base = getattr(sys, '_MEIPASS', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            path = os.path.join(base, 'THIRD-PARTY-LICENSES.md')
            if os.path.isfile(path):
                _open_path(path)
            else:
                __import__("webbrowser").open("https://github.com/yevgeniyglider/HebrewScribe/blob/main/THIRD-PARTY-LICENSES.md")
        _lic_link = tk.Label(frame, text="Third-party licenses",
                             font=(SYSTEM_FONT, _fs(9), "underline"),
                             foreground=C.ACCENT, cursor="hand2")
        _lic_link.pack(pady=(2, 0))
        _lic_link.bind("<Button-1>", _open_licenses)
        _lic_link.bind("<Enter>", lambda e: _lic_link.configure(foreground=C.ACCENT_PRESS))
        _lic_link.bind("<Leave>", lambda e: _lic_link.configure(foreground=C.ACCENT))
        ok_btn = self._make_button(frame, text="OK", command=dlg.destroy)
        ok_btn.pack(pady=(18, 0))
        self._bind_dialog_dismiss(dlg, dlg.destroy)
        self._center_dialog(dlg)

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
