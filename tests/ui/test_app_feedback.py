"""GUI-slice tests for cancellation, completion, self-test and folder scanning.

Headless: harness classes carry only the attributes each unbound
TranscriberApp method reads (established pattern of test_app_incremental.py).
"""

import threading
from pathlib import Path
from unittest.mock import patch

import pytest

import hebrewscribe.ui.app as app_mod
from hebrewscribe.core.worker import SelfTestCheck
from hebrewscribe.ui.app import TranscriberApp


class _FakeWidget:
    """Records configure() calls and reports the last value of each option."""

    def __init__(self, **initial):
        self.options = dict(initial)
        self.bindings = {}

    def configure(self, **kwargs):
        self.options.update(kwargs)

    config = configure

    def cget(self, key):
        return self.options.get(key)

    def bind(self, sequence, func):
        self.bindings[sequence] = func

    def unbind(self, sequence, funcid=None):
        self.bindings.pop(sequence, None)


class _DeadThread:
    @staticmethod
    def is_alive():
        return False


class _LiveThread:
    @staticmethod
    def is_alive():
        return True

    def join(self, timeout=None):
        """A quit waits for the run it just cancelled."""


# ---------------------------------------------------------------------------
# Escape confirmation
# ---------------------------------------------------------------------------

class _EscapeHarness:
    def __init__(self, alive=True):
        self.worker_thread = _LiveThread() if alive else _DeadThread()
        self.cancelled = False

    def request_cancel_now(self):
        self.cancelled = True


_EscapeHarness._on_escape = TranscriberApp._on_escape
_EscapeHarness._from_main_window = TranscriberApp._from_main_window


class TestEscapeConfirms:
    """The confirmation stands between a stray keypress and a running
    batch."""

    def test_a_confirmed_escape_cancels(self):
        app = _EscapeHarness()
        with patch.object(app_mod.messagebox, "askyesno", return_value=True):
            app._on_escape()
        assert app.cancelled is True

    def test_a_declined_escape_leaves_the_run_alone(self):
        app = _EscapeHarness()
        with patch.object(app_mod.messagebox, "askyesno", return_value=False):
            app._on_escape()
        assert app.cancelled is False

    def test_no_dialog_at_all_when_nothing_is_running(self):
        app = _EscapeHarness(alive=False)
        with patch.object(app_mod.messagebox, "askyesno",
                          return_value=True) as ask:
            app._on_escape()
        assert ask.call_count == 0
        assert app.cancelled is False

    def test_a_batch_that_ends_while_the_dialog_is_open_is_not_cancelled(self):
        """A run that ends while the dialog is open is already finished, so
        the liveness check is repeated after the dialog returns."""
        app = _EscapeHarness()

        def _answer_yes_then_finish(*args, **kwargs):
            app.worker_thread = _DeadThread()
            return True

        with patch.object(app_mod.messagebox, "askyesno",
                          side_effect=_answer_yes_then_finish):
            app._on_escape()
        assert app.cancelled is False


class _InWindow:
    """A widget, reporting the window its keypress was typed into."""

    def __init__(self, toplevel):
        self._toplevel = toplevel

    def winfo_toplevel(self):
        return self._toplevel


class _Key:
    """The slice of a Tk key event the shortcut guard reads."""

    def __init__(self, widget):
        self.widget = widget


class _CtrlEnterHarness:
    def __init__(self):
        self.started = 0
        self.readiness_var = _ReadyVar()

    def _run_active(self):
        return False

    def start_transcription(self):
        self.started += 1


class _ReadyVar:
    @staticmethod
    def get():
        return ""


_CtrlEnterHarness._on_ctrl_enter = TranscriberApp._on_ctrl_enter
_CtrlEnterHarness._from_main_window = TranscriberApp._from_main_window


class TestShortcutsStayInTheirWindow:
    """The shortcuts are bound with bind_all, whose bindtag sits behind every
    widget in every window. A dialog that binds Escape for itself returns
    "break" and never gets here; one that has no reason to think about the
    key would otherwise pass it to the run going on behind it."""

    def test_escape_in_a_dialog_leaves_the_run_alone(self):
        app = _EscapeHarness()
        with patch.object(app_mod.messagebox, "askyesno",
                          return_value=True) as ask:
            app._on_escape(_Key(_InWindow(object())))
        assert ask.call_count == 0
        assert app.cancelled is False

    def test_escape_in_the_main_window_still_offers_to_cancel(self):
        app = _EscapeHarness()
        with patch.object(app_mod.messagebox, "askyesno", return_value=True):
            app._on_escape(_Key(_InWindow(app)))
        assert app.cancelled is True

    def test_a_key_the_app_sends_itself_counts_as_the_main_window(self):
        app = _EscapeHarness()
        with patch.object(app_mod.messagebox, "askyesno", return_value=True):
            app._on_escape()
        assert app.cancelled is True

    def test_a_widget_that_names_no_window_is_not_the_main_one(self):
        app = _EscapeHarness()
        with patch.object(app_mod.messagebox, "askyesno",
                          return_value=True) as ask:
            app._on_escape(_Key(object()))
        assert ask.call_count == 0
        assert app.cancelled is False

    def test_ctrl_enter_in_a_dialog_starts_nothing(self):
        app = _CtrlEnterHarness()
        app._on_ctrl_enter(_Key(_InWindow(object())))
        assert app.started == 0

    def test_ctrl_enter_in_the_main_window_still_starts(self):
        app = _CtrlEnterHarness()
        app._on_ctrl_enter(_Key(_InWindow(app)))
        assert app.started == 1


# ---------------------------------------------------------------------------
# Completion notification
# ---------------------------------------------------------------------------

class _NotifyHarness:
    def __init__(self, focused):
        self._focused = focused
        self.belled = False

    def focus_displayof(self):
        return object() if self._focused else None

    def bell(self):
        self.belled = True


_NotifyHarness._notify_completion = TranscriberApp._notify_completion


class TestCompletionNotification:
    def test_a_focused_window_rings_and_sends_no_toast(self):
        app = _NotifyHarness(focused=True)
        with patch.object(app_mod.subprocess, "Popen") as popen:
            app._notify_completion("Done. 3 files")
        assert app.belled is True
        assert popen.call_count == 0, \
            "a focused window gets the banner, not a desktop notification"

    def test_an_unfocused_window_reaches_the_user_somehow(self):
        app = _NotifyHarness(focused=False)
        with patch.object(app_mod.subprocess, "Popen") as popen:
            app._notify_completion("Done. 3 files")
        assert popen.call_count >= 1 or app.belled, \
            "an unfocused completion must reach the user somehow"

    def test_an_unfocused_window_does_not_ring(self):
        """The bell is the focused-window path; unfocused gets a notification.

        Asserted separately from "reaches the user somehow", which is
        satisfied by a bell and so cannot check this. Pinned per platform,
        because the fallback that would ring is chosen by sys.platform.
        """
        for platform in ("darwin", "win32", "linux"):
            app = _NotifyHarness(focused=False)
            with patch.object(app_mod.sys, "platform", platform), \
                 patch.object(app_mod.subprocess, "Popen") as popen:
                app._notify_completion("Done. 3 files")
            assert popen.call_count >= 1, \
                f"{platform}: an unfocused completion must raise a notification"
            assert app.belled is False, \
                f"{platform}: the bell belongs to the focused path"

    def test_a_focus_check_that_raises_still_notifies(self):
        app = _NotifyHarness(focused=False)
        app.focus_displayof = lambda: (_ for _ in ()).throw(RuntimeError("no display"))
        with patch.object(app_mod.subprocess, "Popen"):
            app._notify_completion("Done.")  # must not raise


# ---------------------------------------------------------------------------
# Self-test status and result count
# ---------------------------------------------------------------------------

class _SelfTestResult:
    def __init__(self, checks, passed=True, elapsed=1.0):
        self.checks = checks
        self.passed = passed
        self.elapsed = elapsed
        self.error = None


class _SelfTestHarness:
    def __init__(self, result):
        self._selftest_thread = _DeadThread()
        self._selftest_result = result
        self._selftest_btn = _FakeWidget()
        self._selftest_status = _FakeWidget()
        self.shown = []

    def after(self, delay, func):
        raise AssertionError("must not reschedule once the thread has ended")

    def _show_selftest_result(self, result):
        self.shown.append(result)


_SelfTestHarness._poll_selftest = TranscriberApp._poll_selftest


class TestSelfTestCount:
    """The status line announces a check count, so the result accounts for
    every line the run emits, warnings included."""

    def test_warnings_are_counted_in_the_total(self):
        app = _SelfTestHarness(_SelfTestResult(
            [SelfTestCheck("ok", "a"), SelfTestCheck("ok", "b"), SelfTestCheck("warn", "c")]))
        app._poll_selftest()
        text = app._selftest_status.cget("text")
        assert "2/3 passed" in text, text

    def test_a_warning_is_named_rather_than_counted_as_a_pass(self):
        app = _SelfTestHarness(_SelfTestResult([SelfTestCheck("ok", "a"), SelfTestCheck("warn", "c")]))
        app._poll_selftest()
        text = app._selftest_status.cget("text")
        assert "1/2 passed" in text, text
        assert "1 warning" in text, text

    def test_several_warnings_read_as_plural(self):
        app = _SelfTestHarness(_SelfTestResult(
            [SelfTestCheck("ok", "a"), SelfTestCheck("warn", "b"), SelfTestCheck("warn", "c")]))
        app._poll_selftest()
        assert "2 warnings" in app._selftest_status.cget("text")

    def test_a_clean_run_says_nothing_about_warnings(self):
        app = _SelfTestHarness(_SelfTestResult([SelfTestCheck("ok", "a"), SelfTestCheck("ok", "b")]))
        app._poll_selftest()
        text = app._selftest_status.cget("text")
        assert "2/2 passed" in text, text
        assert "warning" not in text

    def test_failures_are_counted_and_open_the_detail_dialog(self):
        app = _SelfTestHarness(_SelfTestResult(
            [SelfTestCheck("ok", "a"), SelfTestCheck("fail", "b"), SelfTestCheck("warn", "c")], passed=False))
        app._poll_selftest()
        assert "1/3 passed" in app._selftest_status.cget("text")
        assert len(app.shown) == 1

    def test_a_check_that_never_ran_is_reported_as_skipped(self):
        """Speaker identification reports [--] when it is not installed,
        which is the ordinary case; counting it in the total would read a
        healthy machine as 2/3."""
        app = _SelfTestHarness(_SelfTestResult(
            [SelfTestCheck("ok", "a"), SelfTestCheck("ok", "b"), SelfTestCheck("skip", "speakers not installed")]))
        app._poll_selftest()
        text = app._selftest_status.cget("text")
        assert "2/2 passed" in text, text
        assert "1 skipped" in text, text

    def test_warnings_and_skips_are_both_named(self):
        app = _SelfTestHarness(_SelfTestResult(
            [SelfTestCheck("ok", "a"), SelfTestCheck("warn", "b"), SelfTestCheck("skip", "c")]))
        app._poll_selftest()
        text = app._selftest_status.cget("text")
        assert text.startswith("1/2 passed, 1 warning, 1 skipped"), text

    def test_a_clean_run_says_nothing_about_skips(self):
        app = _SelfTestHarness(_SelfTestResult([SelfTestCheck("ok", "a"), SelfTestCheck("ok", "b")]))
        app._poll_selftest()
        assert "skipped" not in app._selftest_status.cget("text")

    def test_an_early_abort_is_counted_from_the_emitted_lines(self):
        """A fatal error ends the run before every check reports, so the
        total comes from the emitted lines."""
        app = _SelfTestHarness(_SelfTestResult([SelfTestCheck("fail", "boom")], passed=False))
        app._poll_selftest()
        assert "0/1 passed" in app._selftest_status.cget("text")


class TestACheckThatProducedNoReport:
    """A check can end without one — the run raised before it could be
    written. The line says so, and stops offering the previous run's
    report, which describes a computer state that has since changed."""

    def _crashed_after_a_pass(self):
        app = _SelfTestHarness(_SelfTestResult([SelfTestCheck("ok", "a")]))
        app._poll_selftest()
        assert app._selftest_status.bindings.get("<Button-1>") is not None
        app._selftest_result = None
        app._poll_selftest()
        return app

    def test_the_line_says_the_check_could_not_finish(self):
        app = self._crashed_after_a_pass()
        assert app._selftest_status.cget("text") == "Error"

    def test_the_earlier_report_is_no_longer_offered(self):
        app = self._crashed_after_a_pass()
        assert app._selftest_status.bindings.get("<Button-1>") is None
        assert not app._selftest_status.cget("cursor")

    def test_nothing_opens_by_itself(self):
        app = self._crashed_after_a_pass()
        assert len(app.shown) == 0

    def test_the_button_is_offered_again(self):
        app = self._crashed_after_a_pass()
        assert app._selftest_btn.cget("state") == "normal"


class TestSelfTestProgress:
    """The first run downloads a model of roughly 75 MB, so the status line
    reports its progress."""

    def test_the_host_keeps_the_latest_step(self):
        host = TranscriberApp._SelfTestHost()
        host.post_event("selftest_progress", step="loading_model")
        assert host.status_text == "Loading test model…"
        host.post_event("selftest_progress", step="transcribing")
        assert host.status_text == "Transcribing test clip…"

    def test_download_progress_becomes_a_percentage(self):
        host = TranscriberApp._SelfTestHost()
        host.post_event("download_progress", downloaded=25, total=100)
        assert host.status_text == "Downloading test model… 25%"

    def test_a_download_of_unknown_size_still_says_something(self):
        host = TranscriberApp._SelfTestHost()
        host.post_event("download_progress", downloaded=25, total=0)
        assert host.status_text == "Downloading test model…"

    def test_a_finished_download_hands_over_to_the_model_load(self):
        """Loading the model is the long part of a first run, so the line
        moves on to it once the download completes."""
        host = TranscriberApp._SelfTestHost()
        host.post_event("download_progress", downloaded=100, total=100)
        host.post_event("download_done")
        assert host.status_text == "Loading model…"

    def test_a_download_that_overshoots_its_total_stops_at_100(self):
        host = TranscriberApp._SelfTestHost()
        host.post_event("download_progress", downloaded=150, total=100)
        assert host.status_text == "Downloading test model… 100%"

    def test_run_events_are_still_dropped(self):
        host = TranscriberApp._SelfTestHost()
        host.post_event("file_started", path="x.mp3", name="x.mp3")
        host.post_event("preview", text="hello")
        assert host.status_text == ""

    def test_the_poller_shows_the_step_while_the_thread_runs(self):
        app = _SelfTestHarness(None)
        app._selftest_thread = _LiveThread()
        app._selftest_host = TranscriberApp._SelfTestHost()
        app._selftest_host.status_text = "Loading test model..."
        scheduled = []
        app.after = lambda delay, func: scheduled.append(delay)
        app._poll_selftest()
        assert app._selftest_status.cget("text") == "Loading test model..."
        assert scheduled == [200]


# ---------------------------------------------------------------------------
# Folder scanning
# ---------------------------------------------------------------------------

class _ScanHarness:
    def __init__(self, run_locked=False):
        self._folder_scan_thread = _DeadThread()
        self._btn_add_folder = _FakeWidget(text="Add folder")
        self._run_locked = run_locked
        self.enabled = {}
        self.appended = []
        self.events = []
        self.notices = []

    def _set_button_enabled(self, btn, enabled):
        self.enabled[id(btn)] = enabled

    def _append_files(self, files):
        self.appended.append(files)

    def post_event(self, kind, **payload):
        self.events.append((kind, payload))

    def _notify_no_files(self, message, title="No files added"):
        self.notices.append(message)

    def after(self, delay, func):
        raise AssertionError("the scan reports through the event queue")


_ScanHarness.add_folder = TranscriberApp.add_folder
_ScanHarness._folder_scan_worker = TranscriberApp._folder_scan_worker
_ScanHarness._folder_scan_active = TranscriberApp._folder_scan_active
_ScanHarness._update_add_button_state = TranscriberApp._update_add_button_state
_ScanHarness._handle_event = TranscriberApp._handle_event


@pytest.fixture()
def tree(tmp_path):
    (tmp_path / "a.mp3").write_bytes(b"x")
    (tmp_path / "notes.txt").write_bytes(b"x")
    nested = tmp_path / "deep" / "deeper"
    nested.mkdir(parents=True)
    (nested / "b.WAV").write_bytes(b"x")
    (nested / "c.pdf").write_bytes(b"x")
    return tmp_path


def _scanned(app):
    """The file list from the event the walk posted."""
    kind, payload = app.events[-1]
    assert kind == "folder_scan_done"
    return sorted(Path(p).name for p in payload["files"])


class TestFolderScan:
    def test_the_walk_is_recursive_and_extension_filtered(self, tree):
        app = _ScanHarness()
        app._folder_scan_worker(str(tree))
        assert _scanned(app) == ["a.mp3", "b.WAV"]

    def test_an_unreadable_entry_does_not_abandon_the_tree(self, tree):
        app = _ScanHarness()
        real_is_file = Path.is_file

        def flaky_is_file(self):
            if self.name == "notes.txt":
                raise OSError(13, "Permission denied")
            return real_is_file(self)

        with patch.object(Path, "is_file", flaky_is_file):
            app._folder_scan_worker(str(tree))
        assert _scanned(app) == ["a.mp3", "b.WAV"]

    def test_a_scan_failure_reports_an_empty_result_not_an_exception(self):
        app = _ScanHarness()
        with patch.object(Path, "rglob", side_effect=OSError("gone")):
            app._folder_scan_worker("/no/such/folder/anywhere")
        assert _scanned(app) == []

    def test_the_walk_reports_the_folder_it_was_given(self, tree):
        """The root travels in the payload, not on the app object."""
        app = _ScanHarness()
        app._folder_scan_worker(str(tree))
        assert app.events[-1][1]["root"] == str(tree)

    def test_results_are_queued_sorted_and_the_button_comes_back(self):
        app = _ScanHarness()
        app._handle_event("folder_scan_done",
                          {"files": ["z.mp3", "a.mp3"], "root": "/x"})
        assert app.appended == [["a.mp3", "z.mp3"]]
        assert app._btn_add_folder.cget("text") == "Add folder"
        assert app.enabled[id(app._btn_add_folder)] is True

    def test_an_empty_result_explains_itself(self):
        app = _ScanHarness()
        app._handle_event("folder_scan_done", {"files": [], "root": "/x"})
        assert len(app.notices) == 1
        assert "/x" in app.notices[0]
        assert app.appended == []

    def test_a_run_started_during_the_scan_leaves_the_button_free(self):
        """A run does not hold this button: the queue is read whenever the
        run states its count, so a folder added mid-batch joins it."""
        app = _ScanHarness(run_locked=True)
        app._handle_event("folder_scan_done",
                          {"files": ["a.mp3"], "root": "/x"})
        assert app.enabled[id(app._btn_add_folder)] is True

    def test_a_scan_holds_the_button_even_while_a_run_is_going(self):
        """The scan is what owns the label, and it owns it either way."""
        app = _ScanHarness(run_locked=True)
        app._folder_scan_thread = _LiveThread()
        app._update_add_button_state()
        assert app.enabled[id(app._btn_add_folder)] is False
        assert app._btn_add_folder.cget("text") == "⌛ Scanning…"

    def test_a_scan_in_progress_holds_the_button_and_says_so(self):
        app = _ScanHarness()
        app._folder_scan_thread = _LiveThread()
        app._update_add_button_state()
        assert app.enabled[id(app._btn_add_folder)] is False
        assert app._btn_add_folder.cget("text") == "\u231b Scanning\u2026"


class TestAddFolderDoesNotBlock:
    """The walk runs off the GUI thread so the window stays responsive on
    large trees."""

    def test_the_walk_runs_on_a_background_thread(self, tree):
        app = _ScanHarness()
        started = {}

        class _RecordingThread:
            def __init__(self, target=None, args=(), daemon=None):
                started["target"] = target
                started["args"] = args
                started["daemon"] = daemon

            def start(self):
                started["started"] = True

            def is_alive(self):
                return False

        with patch.object(app_mod.filedialog, "askdirectory",
                          return_value=str(tree)), \
                patch.object(app_mod.threading, "Thread", _RecordingThread):
            app.add_folder()
        assert started.get("started") is True
        assert started.get("daemon") is True
        assert started["target"] == app._folder_scan_worker
        assert started["args"] == (str(tree),)

    def test_a_cancelled_dialog_starts_nothing(self):
        app = _ScanHarness()
        with patch.object(app_mod.filedialog, "askdirectory",
                          return_value=""), \
                patch.object(app_mod.threading, "Thread") as thread:
            app.add_folder()
        assert thread.call_count == 0

    def test_a_scan_in_progress_is_never_asked_for_a_folder(self):
        """The guard sits above the dialog, so a folder the user picks during
        a scan cannot be collected and then dropped."""
        app = _ScanHarness()
        app._folder_scan_thread = _LiveThread()
        with patch.object(app_mod.filedialog, "askdirectory") as ask, \
                patch.object(app_mod.threading, "Thread") as thread:
            app.add_folder()
        assert ask.call_count == 0
        assert thread.call_count == 0


# ---------------------------------------------------------------------------
# Dictation asks before a first download, exactly as a batch does
# ---------------------------------------------------------------------------

class _PlanCardStub:
    """Moving the plan card, for a harness that only needs it to move.

    The card's contents are the plan-card tests' subject; here it is one of
    the panels the dictation pane has to displace.
    """

    def _hide_plan_card(self):
        if self._plan_card.winfo_manager():
            self._plan_card.pack_forget()

    def _show_plan_card(self):
        if not self._plan_card.winfo_manager():
            self._plan_card.pack(fill="x")

    def _refresh_plan_card(self):
        pass


class _DictationStartHarness(_PlanCardStub):
    """Carries only what _start_recording reads before it builds a recorder."""

    _RUN_BUSY_TITLE = "HebrewScribe is busy"

    def __init__(self, confirm=True):
        self.worker_thread = _DeadThread()
        self.confirm = confirm
        self.confirm_calls = 0
        self.confirmed_specs = []
        self.panels_touched = []
        self.recorder_built = False
        self._recorder = None
        self._recording_locked = False
        self.model_var = _FakeVar("acme/model [hub]")
        self.language_var = _FakeVar("he")
        self.device_var = _FakeVar("auto")
        self.compute_type_var = _FakeVar("auto")
        self.model_map = {"acme/model [hub]": "acme/model"}
        self.record_button = None
        self.diarize_check = None
        self._sash_restored = 0
        self._plan_card = _FakePanel(self, "plan")
        self._run_details_frame = _FakePanel(self, "run_details")
        # Not on screen until dictation starts, as in the real window.
        self._recording_panel = _FakePanel(self, "recording", mapped=False)
        self._run_subtitle = _FakeWidget(text="")
        self._rec_status_var = _FakeVar("")

    # --- the pieces _start_recording calls into ---
    def _confirm_first_download(self, model_spec=""):
        self.confirm_calls += 1
        self.confirmed_specs.append(model_spec)
        return self.confirm

    def get_selected_model_spec(self):
        return self.model_map.get(self.model_var.get(), "")

    def _notify_run_busy(self, clause):
        self.panels_touched.append(("busy", clause))

    def _selftest_active(self):
        return False

    def _widen_for_recording(self):
        self.panels_touched.append(("widen", None))

    _BTN_STYLES = TranscriberApp._BTN_STYLES
    _show_recording_panel = TranscriberApp._show_recording_panel
    _hide_recording_panel = TranscriberApp._hide_recording_panel
    _reset_record_button = TranscriberApp._reset_record_button

    def _restore_pre_recording_sash(self):
        self._sash_restored += 1

    def _set_recording_locked(self, locked):
        self._recording_locked = locked

    def post_event(self, kind, **payload):
        pass


class _FakeVar:
    def __init__(self, value=""):
        self._v = value

    def get(self):
        return self._v

    def set(self, v):
        self._v = v


class _FakePanel:
    def __init__(self, owner, name, mapped=True):
        self.owner = owner
        self.name = name
        self._mapped = mapped

    def winfo_manager(self):
        return "pack" if self._mapped else ""

    def pack_forget(self):
        self._mapped = False
        self.owner.panels_touched.append(("pack_forget", self.name))

    def pack(self, **kwargs):
        self._mapped = True
        self.owner.panels_touched.append(("pack", self.name))


_DictationStartHarness._start_recording = TranscriberApp._start_recording


class TestDictationConfirmsFirstDownload:
    """Record reaches the same multi-gigabyte download Start does, so it asks
    the same question first — and asks it before anything on screen moves."""

    def test_declining_leaves_the_window_untouched(self):
        app = _DictationStartHarness(confirm=False)
        with patch.object(app_mod, "messagebox") as mb:
            app._start_recording()
            assert mb.showerror.call_count == 0
        assert app.confirm_calls == 1
        assert app.panels_touched == [], app.panels_touched
        assert app._recorder is None
        assert app._recording_locked is False

    def test_accepting_goes_on_to_build_the_recorder(self):
        app = _DictationStartHarness(confirm=True)
        built = {}

        class _FakeRecorder:
            def __init__(self, **kwargs):
                built.update(kwargs)

            def start(self):
                built["started"] = True

        import hebrewscribe.core.recorder as rec_mod
        with patch.object(rec_mod, "LiveRecorder", _FakeRecorder):
            app._start_recording()

        assert app.confirm_calls == 1
        assert built.get("started") is True
        assert built["model_spec"] == "acme/model"
        assert app._recording_locked is True
        assert ("pack", "recording") in app.panels_touched

    def test_no_model_still_refuses_before_asking(self):
        app = _DictationStartHarness(confirm=True)
        app.model_map = {}
        with patch.object(app_mod, "messagebox") as mb:
            app._start_recording()
            assert mb.showerror.call_count == 1
        assert app.confirm_calls == 0
        assert app.panels_touched == []

    def test_a_short_size_name_becomes_the_repository_that_will_be_fetched(self):
        """Dictation transcribes with faster-whisper whatever the engine
        setting says. A short size name from another engine\'s model list
        would be fetched without a word and without progress, so it is
        resolved before it is asked about or handed over."""
        app = _DictationStartHarness(confirm=True)
        app.model_var.set("large [local]")
        app.model_map = {"large [local]": "large"}
        built = {}

        class _FakeRecorder:
            def __init__(self, **kwargs):
                built.update(kwargs)

            def start(self):
                built["started"] = True

        import hebrewscribe.core.recorder as rec_mod
        with patch.object(app_mod, "faster_whisper_repo",
                          return_value="Systran/faster-whisper-large-v3"), \
                patch.object(rec_mod, "LiveRecorder", _FakeRecorder):
            app._start_recording()

        assert app.confirmed_specs == ["Systran/faster-whisper-large-v3"]
        assert built["model_spec"] == "Systran/faster-whisper-large-v3"


class TestDictationThatCannotReachTheMicrophone:
    """Opening the audio stream can fail — no microphone attached, or one
    another program is holding. Nothing of dictation ever ran, so nothing
    of it is left on screen: the pane, the button and the frozen controls
    all go back the way they were."""

    def _failed_start(self):
        app = _DictationStartHarness(confirm=True)
        app.record_button = _FakeWidget(text="  Stop recording  ")

        class _FailingRecorder:
            def __init__(self, **kwargs):
                pass

            def start(self):
                raise OSError("no default input device")

        import hebrewscribe.core.recorder as rec_mod
        with patch.object(rec_mod, "LiveRecorder", _FailingRecorder):
            with pytest.raises(OSError):
                app._start_recording()
        return app

    def test_the_controls_are_free_again(self):
        assert self._failed_start()._recording_locked is False

    def test_the_button_offers_to_record_again(self):
        app = self._failed_start()
        assert app.record_button.cget("text").strip() == "Record"

    def test_the_pane_it_opened_is_gone(self):
        app = self._failed_start()
        assert ("pack_forget", "recording") in app.panels_touched
        assert app._plan_card.winfo_manager()
        assert app._sash_restored == 1

    def test_no_recorder_is_left_behind(self):
        assert self._failed_start()._recorder is None


# ---------------------------------------------------------------------------
# Dictation holds the microphone, and says so
# ---------------------------------------------------------------------------

class _RecordingBusyHarness:
    _RECORDING_BUSY_TITLE = TranscriberApp._RECORDING_BUSY_TITLE
    _notify_recording_busy = TranscriberApp._notify_recording_busy

    def __init__(self, recording=True):
        self.recording = recording
        self.opened = False

    def _run_active(self):
        return False

    def _recording_active(self):
        return self.recording

    # Everything _open_advanced_dialog would go on to touch.
    def _update_model_dir_button_state(self):
        self.opened = True

    def _notify_run_busy(self, what, defer=False):
        raise AssertionError("wrong state reported")


class TestDictationRefusesTheSettingsAndTheCheck:
    """The settings dialog carries the engine and device dictation is already
    using, and the check loads a second engine onto that same device. Both are
    refused during a run; both must be refused during dictation too."""

    def test_settings_are_refused_while_dictating(self):
        app = _RecordingBusyHarness(recording=True)
        shown = []
        with patch.object(app_mod.messagebox, "showinfo",
                          side_effect=lambda t, m, **k: shown.append((t, m))):
            TranscriberApp._open_advanced_dialog(app)
        assert app.opened is False
        assert shown and shown[0][0] == TranscriberApp._RECORDING_BUSY_TITLE
        assert "Dictation is running" in shown[0][1]
        assert "Stop dictation first" in shown[0][1]

    def test_the_refusal_names_its_parent_window(self):
        app = _RecordingBusyHarness(recording=True)
        seen = {}
        with patch.object(app_mod.messagebox, "showinfo",
                          side_effect=lambda t, m, **k: seen.update(k)):
            app._notify_recording_busy("the check can't start.")
        assert seen.get("parent") is app

    def test_the_two_busy_states_do_not_share_a_title(self):
        assert (TranscriberApp._RECORDING_BUSY_TITLE
                != TranscriberApp._RUN_BUSY_TITLE)


class TestShowingTheDictationPane:
    """The helper the quit prompt leans on: it brings the pane to the front
    of the right-hand panel, over whichever panel is there."""

    class _Harness(_PlanCardStub):
        _show_recording_panel = TranscriberApp._show_recording_panel

        def __init__(self):
            self.shown = []
            self._plan_card = _FakePanel(self, "plan", mapped=False)
            self._run_details_frame = _FakePanel(self, "run_details", mapped=True)
            self._recording_panel = _FakePanel(self, "recording", mapped=False)
            self.panels_touched = []

    def test_showing_the_pane_takes_the_run_panel_down(self):
        app = self._Harness()
        app._show_recording_panel()
        assert ("pack_forget", "run_details") in app.panels_touched
        assert ("pack", "recording") in app.panels_touched

    def test_showing_it_twice_does_not_pack_it_twice(self):
        app = self._Harness()
        app._show_recording_panel()
        app.panels_touched.clear()
        app._show_recording_panel()
        assert app.panels_touched == []


# ---------------------------------------------------------------------------
# The computer check holds an engine of its own
# ---------------------------------------------------------------------------

class _CheckBusyHarness:
    """Carries only what the three guards read while a check is running."""

    _SELFTEST_BUSY_TITLE = TranscriberApp._SELFTEST_BUSY_TITLE
    _notify_selftest_busy = TranscriberApp._notify_selftest_busy
    _selftest_active = TranscriberApp._selftest_active
    validate_before_run = TranscriberApp.validate_before_run
    _start_recording = TranscriberApp._start_recording
    _run_selftest = TranscriberApp._run_selftest

    def __init__(self, checking=True):
        self._selftest_thread = _LiveThread() if checking else _DeadThread()
        self.worker_thread = _DeadThread()
        self.readiness_var = _FakeVar("")
        self._selftest_btn = _FakeWidget(text="▶ Run check", state="normal")
        self._selftest_status = _FakeWidget(text="")
        self.went_on = False

    def _run_active(self):
        return False

    def _recording_active(self):
        return False

    def _notify_run_busy(self, what, defer=False):
        raise AssertionError("the wrong busy state was reported")

    def _notify_recording_busy(self, what):
        raise AssertionError("the wrong busy state was reported")

    # Everything each guarded method would go on to touch.
    def _check_readiness(self):
        self.went_on = True

    def get_selected_model_spec(self):
        self.went_on = True
        return "acme/model"

    def _confirm_first_download(self):
        self.went_on = True
        return False


class TestTheComputerCheckIsRefusedBothWays:
    """The check loads a second engine on the selected device at the selected
    precision. A transcription and dictation refuse to start over it, exactly
    as it refuses to start over them."""

    def test_a_transcription_will_not_start_over_the_check(self):
        app = _CheckBusyHarness(checking=True)
        shown = []
        with patch.object(app_mod.messagebox, "showinfo",
                          side_effect=lambda t, m, **k: shown.append((t, m))):
            assert app.validate_before_run() is None
        assert app.went_on is False
        assert shown and shown[0][0] == TranscriberApp._SELFTEST_BUSY_TITLE
        assert "computer check is running" in shown[0][1]

    def test_dictation_will_not_start_over_the_check(self):
        app = _CheckBusyHarness(checking=True)
        shown = []
        with patch.object(app_mod.messagebox, "showinfo",
                          side_effect=lambda t, m, **k: shown.append((t, m))):
            app._start_recording()
        assert app.went_on is False
        assert shown and shown[0][0] == TranscriberApp._SELFTEST_BUSY_TITLE

    def test_the_refusal_names_its_parent_window(self):
        app = _CheckBusyHarness(checking=True)
        seen = {}
        with patch.object(app_mod.messagebox, "showinfo",
                          side_effect=lambda t, m, **k: seen.update(k)):
            app._notify_selftest_busy("dictation can't start.")
        assert seen.get("parent") is app

    def test_a_second_check_will_not_start_over_the_first(self):
        app = _CheckBusyHarness(checking=True)
        app._run_selftest()
        assert app._selftest_btn.cget("state") == "normal"
        assert app._selftest_status.cget("text") == ""

    def test_an_idle_check_refuses_nothing(self):
        app = _CheckBusyHarness(checking=False)
        with patch.object(app_mod.messagebox, "showinfo",
                          side_effect=AssertionError("nothing to refuse")):
            assert app.validate_before_run() is None  # stopped by the download prompt
        assert app.went_on is True

    def test_a_check_never_run_leaves_no_attribute_to_read(self):
        """The thread exists only once a check has been started, so the
        predicate answers from its absence rather than raising."""
        app = _CheckBusyHarness(checking=False)
        del app._selftest_thread
        assert app._selftest_active() is False

    def test_the_three_busy_states_do_not_share_a_title(self):
        assert len({TranscriberApp._RUN_BUSY_TITLE,
                    TranscriberApp._RECORDING_BUSY_TITLE,
                    TranscriberApp._SELFTEST_BUSY_TITLE}) == 3


# ---------------------------------------------------------------------------
# Turning live recording off settles the text that goes with it
# ---------------------------------------------------------------------------

class _FakeText:
    """The two calls the dictation pane answers outside Tk: read all, delete all."""

    def __init__(self, text=""):
        self._text = text

    def get(self, start, end):
        return self._text

    def delete(self, start, end):
        self._text = ""


class _DictationToggleHarness(_PlanCardStub):
    """Carries only what the experimental toggle reads."""

    _update_recording_visibility = TranscriberApp._update_recording_visibility
    _hide_recording_panel = TranscriberApp._hide_recording_panel
    _confirm_dictation_off = TranscriberApp._confirm_dictation_off
    _unsaved_dictation = TranscriberApp._unsaved_dictation

    def __init__(self, text="", saved="", enabled=False):
        self._experimental_recording_var = _FakeVar(enabled)
        self._rec_text = _FakeText(text)
        self._rec_saved_text = saved
        self._adv_dialog = object()
        self.record_button = None
        self.panels_touched = []
        self._sash_restored = 0
        self._recording_panel = _FakePanel(self, "recording", mapped=True)
        self._plan_card = _FakePanel(self, "plan", mapped=False)
        self._run_details_frame = _FakePanel(self, "run_details", mapped=False)
        self._run_subtitle = _FakeWidget(text="Live speech-to-text")
        self.saved_config = 0

    def _recording_active(self):
        return False

    def _restore_pre_recording_sash(self):
        self._sash_restored += 1

    def save_config_from_ui(self):
        self.saved_config += 1


class TestTurningDictationOffSettlesItsText:
    """The pane is the only place dictated text lives, and turning the
    feature off takes the pane with it — so the text is settled at the
    toggle rather than left behind for the quit prompt to find."""

    def test_unsaved_text_is_confirmed_before_the_feature_goes(self):
        app = _DictationToggleHarness(text="shalom")
        with patch.object(app_mod.messagebox, "askyesno",
                          return_value=True) as ask:
            app._update_recording_visibility()
        assert ask.call_count == 1
        assert app._unsaved_dictation() is False
        assert ("pack_forget", "recording") in app.panels_touched
        assert app.saved_config == 1

    def test_declining_leaves_the_feature_and_the_text_alone(self):
        app = _DictationToggleHarness(text="shalom")
        with patch.object(app_mod.messagebox, "askyesno", return_value=False):
            app._update_recording_visibility()
        assert app._experimental_recording_var.get() is True
        assert app._unsaved_dictation() is True
        assert app.panels_touched == []
        assert app.saved_config == 0

    def test_saved_text_needs_no_question(self):
        app = _DictationToggleHarness(text="shalom", saved="shalom")
        with patch.object(app_mod.messagebox, "askyesno",
                          side_effect=AssertionError("nothing is at risk")):
            app._update_recording_visibility()
        assert ("pack_forget", "recording") in app.panels_touched

    def test_an_empty_pane_needs_no_question(self):
        app = _DictationToggleHarness(text="")
        with patch.object(app_mod.messagebox, "askyesno",
                          side_effect=AssertionError("nothing is at risk")):
            app._update_recording_visibility()
        assert app.saved_config == 1

    def test_turning_it_on_takes_nothing_away(self):
        app = _DictationToggleHarness(text="shalom", enabled=True)
        with patch.object(app_mod.messagebox, "askyesno",
                          side_effect=AssertionError("nothing is being taken away")):
            app._update_recording_visibility()
        assert app.saved_config == 1


# ---------------------------------------------------------------------------
# Quitting
# ---------------------------------------------------------------------------

class _FakeInhibitor:
    def __init__(self):
        self.released = 0

    def release(self):
        self.released += 1


class _ClosingRecorder:
    def __init__(self):
        self.stopped = []

    def stop(self, wait=True):
        self.stopped.append(wait)


class _FakeSession:
    """Records what quitting asks of the run."""

    def __init__(self):
        self.cancelled = 0

    def cancel(self):
        self.cancelled += 1


class _JoinableThread(_LiveThread):
    """A run that stops when it is asked to, and records the wait."""

    def __init__(self, stops=True):
        self.joins = []
        self._stops = stops
        self._alive = True

    def is_alive(self):
        return self._alive

    def join(self, timeout=None):
        self.joins.append(timeout)
        if self._stops:
            self._alive = False


class _QuitHarness(_PlanCardStub):
    """Carries only what _on_close reads on its way out."""

    _on_close = TranscriberApp._on_close
    _unsaved_dictation = TranscriberApp._unsaved_dictation
    _show_recording_panel = TranscriberApp._show_recording_panel

    def __init__(self, running=False, text="", saved="", thread=None):
        self._session = _FakeSession()
        self.cancelled_ids = []
        self.tickers_stopped = []
        self._event_poll_id = "after#event"
        self._selftest_poll_id = "after#selftest"
        self.worker_thread = thread or (
            _LiveThread() if running else _DeadThread())
        self._rec_text = _FakeText(text)
        self._rec_saved_text = saved
        self._recorder = None
        self.panels_touched = []
        self.widened = 0
        self.destroyed = False
        self.saved_config = 0
        self._plan_card = _FakePanel(self, "plan", mapped=False)
        self._run_details_frame = _FakePanel(self, "run_details", mapped=True)
        self._recording_panel = _FakePanel(self, "recording", mapped=False)
        self._sleep_inhibitor = _FakeInhibitor()

    def _run_active(self):
        return self.worker_thread.is_alive()

    # --- the clock the window keeps, and what a quit must take off it ---
    _cancel_scheduled = TranscriberApp._cancel_scheduled

    def after_cancel(self, after_id):
        self.cancelled_ids.append(after_id)

    def _stop_elapsed_ticker(self):
        self.tickers_stopped.append("elapsed")

    def _stop_vram_ticker(self):
        self.tickers_stopped.append("vram")

    def _stop_pause_blink(self):
        self.tickers_stopped.append("pause blink")

    def _widen_for_recording(self):
        self.widened += 1

    def save_config_from_ui(self):
        self.saved_config += 1

    def destroy(self):
        self.destroyed = True


class TestQuittingConfirmsWhatItWouldDestroy:
    """_on_close is the one way out of the app, and both things worth a
    prompt are read there: a transcription in flight, and dictated text with
    no file behind it."""

    def test_a_quiet_quit_asks_nothing(self):
        app = _QuitHarness()
        with patch.object(app_mod.messagebox, "askyesno",
                          side_effect=AssertionError("nothing would be lost")):
            app._on_close()
        assert app.destroyed is True
        assert app.saved_config == 1

    def test_unsaved_dictation_is_put_back_on_screen_before_it_is_named(self):
        app = _QuitHarness(text="shalom")
        with patch.object(app_mod.messagebox, "askyesno",
                          return_value=True) as ask:
            app._on_close()
        assert ("pack", "recording") in app.panels_touched
        # The split is deliberately left alone: the pane remembers one to put
        # back when a run follows, and widening again would drop it.
        assert app.widened == 0
        assert ask.call_count == 1
        assert app.destroyed is True

    def test_the_window_leaves_nothing_on_the_clock(self):
        """Tk fires a scheduled callback by name, and a name that no longer
        exists raises into the event loop — where a packaged build has no
        console for it to reach. Everything repeating comes off before the
        window is destroyed."""
        app = _QuitHarness()
        with patch.object(app_mod.messagebox, "askyesno", return_value=True):
            app._on_close()
        assert set(app.cancelled_ids) == {"after#event", "after#selftest"}
        assert app._event_poll_id is None
        assert app._selftest_poll_id is None
        assert set(app.tickers_stopped) == {"elapsed", "vram", "pause blink"}
        assert app.destroyed is True

    def test_a_quit_that_is_declined_leaves_the_clock_running(self):
        app = _QuitHarness(text="shalom")
        with patch.object(app_mod.messagebox, "askyesno", return_value=False):
            app._on_close()
        assert app.cancelled_ids == []
        assert app.tickers_stopped == []
        assert app.destroyed is False

    def test_quitting_a_run_stops_it_before_the_window_goes(self):
        """The prompt asks; this is the acting on the answer.

        The worker is a daemon thread, so a window that closes without
        cancelling leaves it transcribing until the interpreter exits and
        then kills it wherever it is — including part way through writing a
        transcript, which leaves a file that looks finished and is not.
        """
        thread = _JoinableThread()
        app = _QuitHarness(thread=thread)
        with patch.object(app_mod.messagebox, "askyesno", return_value=True):
            app._on_close()
        assert app._session.cancelled == 1
        assert thread.joins and thread.joins[0] > 0
        assert app.destroyed is True

    def test_a_run_that_will_not_stop_does_not_trap_the_window(self):
        """Model load cannot be interrupted, so the wait is bounded: the
        window still closes rather than hanging on a thread that is not
        looking at the flag yet."""
        thread = _JoinableThread(stops=False)
        app = _QuitHarness(thread=thread)
        with patch.object(app_mod.messagebox, "askyesno", return_value=True):
            app._on_close()
        assert app._session.cancelled == 1
        assert app.destroyed is True

    def test_declining_the_quit_leaves_the_run_alone(self):
        thread = _JoinableThread()
        app = _QuitHarness(thread=thread)
        with patch.object(app_mod.messagebox, "askyesno", return_value=False):
            app._on_close()
        assert app._session.cancelled == 0
        assert thread.joins == []
        assert app.destroyed is False

    def test_a_quiet_quit_cancels_nothing(self):
        app = _QuitHarness()
        with patch.object(app_mod.messagebox, "askyesno", return_value=True):
            app._on_close()
        assert app._session.cancelled == 0
        assert app.destroyed is True

    def test_the_pane_is_not_dragged_over_a_running_transcription(self):
        app = _QuitHarness(running=True, text="shalom")
        with patch.object(app_mod.messagebox, "askyesno", return_value=True):
            app._on_close()
        assert ("pack", "recording") not in app.panels_touched
        assert app.widened == 0
        assert app.destroyed is True

    def test_declining_the_dictation_prompt_keeps_the_window(self):
        app = _QuitHarness(text="shalom")
        app._recorder = _ClosingRecorder()
        with patch.object(app_mod.messagebox, "askyesno", return_value=False):
            app._on_close()
        assert app.destroyed is False
        assert app._recorder is not None
        assert app.saved_config == 0

    def test_declining_the_run_prompt_never_reaches_the_dictation_one(self):
        app = _QuitHarness(running=True, text="shalom")
        with patch.object(app_mod.messagebox, "askyesno",
                          return_value=False) as ask:
            app._on_close()
        assert ask.call_count == 1
        assert app.destroyed is False

    def test_saved_dictation_is_not_called_a_loss(self):
        app = _QuitHarness(text="shalom", saved="shalom")
        with patch.object(app_mod.messagebox, "askyesno",
                          side_effect=AssertionError("the text is on disk")):
            app._on_close()
        assert app.destroyed is True

    def test_the_recorder_is_released_without_a_join(self):
        app = _QuitHarness()
        app._recorder = recorder = _ClosingRecorder()
        app._on_close()
        assert recorder.stopped == [False]
        assert app._recorder is None

    def test_a_config_save_that_fails_still_lets_the_app_close(self):
        app = _QuitHarness()
        app.save_config_from_ui = lambda: (_ for _ in ()).throw(OSError("disk full"))
        app._on_close()
        assert app.destroyed is True
        assert app._sleep_inhibitor.released == 1


class _RecTextHarness:
    """Carries only what the rec_text branch of _handle_event reads."""

    _handle_event = TranscriberApp._handle_event
    _bidi_display = staticmethod(TranscriberApp._bidi_display)

    def __init__(self, enabled=True, view=(0.0, 1.0)):
        self._experimental_recording_var = _FakeVar(enabled)
        self._rec_text = _FakeInsertText(view)


class _FakeInsertText:
    """The dictation pane as the event path uses it: append, ask where the
    view sits, and scroll to the end. ``followed`` counts the scrolls."""

    def __init__(self, view=(0.0, 1.0)):
        self.inserted = []
        self.view = view
        self.followed = 0

    def insert(self, index, text, tag=None):
        self.inserted.append(text)

    def yview(self):
        return self.view

    def see(self, index):
        self.followed += 1


class TestLateDictationTextHasNowhereToGo:
    """A sentence still being transcribed at Stop arrives a moment later. If
    live recording has been switched off by then, the pane it belongs in has
    gone with the feature."""

    def test_text_arriving_after_the_feature_is_off_is_dropped(self):
        app = _RecTextHarness(enabled=False)
        app._handle_event("rec_text", {"text": "shalom", "language": "he"})
        assert app._rec_text.inserted == []

    def test_text_arriving_while_it_is_on_still_lands(self):
        app = _RecTextHarness(enabled=True)
        app._handle_event("rec_text", {"text": "shalom", "language": "he"})
        assert len(app._rec_text.inserted) == 1
        assert "shalom" in app._rec_text.inserted[0]


class TestDictationTextDoesNotDragTheReaderDown:
    """Someone scrolled back to re-read an earlier line stays on it while the
    next line arrives underneath; a reader already at the bottom goes on being
    carried along with the speech."""

    def test_a_reader_scrolled_up_is_left_where_they_are(self):
        app = _RecTextHarness(view=(0.0, 0.157))
        app._handle_event("rec_text", {"text": "shalom", "language": "he"})
        assert app._rec_text.followed == 0
        assert len(app._rec_text.inserted) == 1

    def test_a_reader_at_the_bottom_is_carried_along(self):
        app = _RecTextHarness(view=(0.845, 1.0))
        app._handle_event("rec_text", {"text": "shalom", "language": "he"})
        assert app._rec_text.followed == 1

    def test_an_empty_pane_counts_as_the_bottom(self):
        app = _RecTextHarness(view=(0.0, 1.0))
        app._handle_event("rec_text", {"text": "shalom", "language": "he"})
        assert app._rec_text.followed == 1


class _SaveRecTextHarness:
    """Carries only what the dictation save handler reads."""

    _save_rec_text = TranscriberApp._save_rec_text

    def __init__(self, text="shalom", output_dir=""):
        self._rec_text = _FakeText(text)
        self.output_dir_var = _FakeVar(output_dir)
        self._rec_saved_text = ""


class TestSavingDictationOpensAUsableDialog:
    """The save dialog is anchored to the window that raised it and opens with
    a name already in the field, so the transcript can be kept in one press."""

    @staticmethod
    def _kwargs(harness):
        seen = {}

        def capture(*args, **kw):
            seen.update(kw)
            return ""

        with patch("tkinter.filedialog.asksaveasfilename", capture,
                   create=True):
            harness._save_rec_text()
        return seen

    def test_the_dialog_is_anchored_to_the_window(self):
        app = _SaveRecTextHarness()
        assert self._kwargs(app)["parent"] is app

    def test_the_field_opens_with_a_dated_name(self):
        import re
        name = self._kwargs(_SaveRecTextHarness())["initialfile"]
        assert re.match(r"transcript-\d{4}-\d{2}-\d{2}\.txt$", name)

    def test_the_name_carries_no_character_a_file_may_not_have(self):
        name = self._kwargs(_SaveRecTextHarness())["initialfile"]
        assert not set(name) & set(':*?"<>|/\\')

    def test_the_dialog_opens_where_the_transcripts_go(self):
        app = _SaveRecTextHarness(output_dir="D:/recordings")
        assert self._kwargs(app)["initialdir"] == "D:/recordings"

    def test_the_output_folder_is_read_and_not_written_back(self):
        app = _SaveRecTextHarness(output_dir="D:/recordings")
        self._kwargs(app)
        assert app.output_dir_var.get() == "D:/recordings"

    def test_an_empty_pane_raises_no_dialog(self):
        app = _SaveRecTextHarness(text="   ")
        assert self._kwargs(app) == {}
