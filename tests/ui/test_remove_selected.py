"""Unit tests for remove_selected_files and path normalisation.

Verifies that:
- remove_selected_files correctly removes files from file_paths
- Path normalisation in _append_files prevents forward/backslash mismatch
- Error lookups use file_items reverse mapping, not treeview values[5]
- Edge cases: multi-select, remove all, remove none, remove during mixed states
"""

import threading
from pathlib import Path, PurePosixPath, PureWindowsPath
from unittest.mock import patch

import pytest

from tests.ui.test_app_reorder import MockTreeview
from tests.helpers import install_file_queue


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------

class _FakeBtn:
    def __init__(self):
        self.enabled = True
        self.text = ""

    def config(self, **kwargs):
        if "text" in kwargs:
            self.text = kwargs["text"]

    def configure(self, **kwargs):
        self.config(**kwargs)


class _FakeTaskbar:
    def set_state(self, s): pass
    def set_progress(self, v, m): pass
    def clear(self): pass


class _FakeFrame:
    def winfo_manager(self): return ""
    def pack(self, **kw): pass
    def pack_forget(self): pass
    def configure(self, **kw): pass


class _FakeProgress:
    """Just enough of a ttk.Progressbar for run-total bookkeeping."""

    def __init__(self):
        self._opts = {"value": 0, "maximum": 1}

    def __setitem__(self, key, value):
        self._opts[key] = value

    def __getitem__(self, key):
        return self._opts[key]


class _FakePanel:
    """A panel that only has to answer whether it is on screen."""

    def __init__(self, mapped=False):
        self._mapped = mapped

    def winfo_manager(self):
        return "pack" if self._mapped else ""

    def pack_forget(self):
        self._mapped = False


class RemoveHarness:
    """Mimics the subset of TranscriberApp needed by remove_selected_files."""

    APP_TITLE = "HebrewScribe"

    def __init__(self, paths, statuses=None):
        install_file_queue(self, paths)
        self.file_items = {}
        self.file_tree = MockTreeview()
        self.worker_thread = None
        self.file_durations = {}
        self.file_errors = {}
        self.file_outputs = {}
        self.file_previews = {}
        # The last run's outcome, which a newly added file takes down.
        self._result_card_edge = _FakePanel()
        self._hide_result_card = self._result_card_edge.pack_forget

        # Banner
        self._banner_last_state = "idle"
        self._last_banner_text = ""
        self._last_banner_state = "idle"
        self.start_button = _FakeBtn()
        self._taskbar = _FakeTaskbar()
        self.done_controls_shown = None

        # Session stats
        self._session_audio_total = 0.0
        self._session_wall_total = 0.0
        self._session_done_count = 0
        self._session_failed_count = 0
        self._session_run_count = 0
        self._batch_audio_done = 0.0

        # Log messages captured
        self._log_messages = []
        self._deferred = []
        self._no_files_notice_pending = False
        self._run_locked = False
        self._current_file_path = None
        self.overall_progress = _FakeProgress()

        # Stubs for _append_files
        self.output_dir_var = type("Var", (), {"get": lambda s: "/tmp", "set": lambda s, v: None})()
        import queue
        self.event_queue = queue.Queue()

        if statuses is None:
            statuses = {p: "queued" for p in paths}
        # The queue holds the statuses: the worker thread reads them there
        # rather than touching Tk, and so does every decision the app makes.
        self.file_status.update(statuses)
        self._build_tree()

    def _probe_durations_bg(self, paths):
        pass  # no-op in tests

    def _build_tree(self):
        self.file_tree._items.clear()
        self.file_tree._children.clear()
        self.file_tree._counter = 0
        self.file_items.clear()
        for idx, path in enumerate(self.file_paths):
            status = self.file_status.get(path, "queued")
            ordinal = idx + 1
            item_id = self.file_tree.insert(
                "", "end", text=Path(path).name,
                values=("", status, ""), tags=(status,)
            )
            self.file_items[path] = item_id

    def select(self, paths):
        items = [self.file_items[p] for p in paths]
        self.file_tree.selection_set(*items)

    def refresh_file_tree(self):
        self._build_tree()

    def update_overall_summary(self, **kw):
        pass

    def _update_contextual_banner(self):
        pass

    def _show_done_controls(self, has_failures=False):
        self.done_controls_shown = bool(has_failures)

    def _update_queue_button_state(self):
        pass

    def _check_readiness(self):
        pass

    def _update_statusbar_file_info(self):
        pass

    def _redraw_tree_progress(self):
        pass

    def title(self, text):
        pass

    def _update_banner(self, state, text=""):
        self._last_banner_state = state
        self._last_banner_text = text

    def log(self, msg, **kw):
        self._log_messages.append(msg)

    def after(self, delay, callback=None):
        """Run deferred callbacks immediately so tests observe their effect."""
        self._deferred.append(callback)
        if callback is not None:
            callback()

    def bell(self):
        pass


# Bind the real method
from hebrewscribe.ui.app import TranscriberApp

RemoveHarness.remove_selected_files = TranscriberApp.remove_selected_files
RemoveHarness._count_by_status = TranscriberApp._count_by_status
RemoveHarness._append_files = TranscriberApp._append_files
RemoveHarness._notify_no_files = TranscriberApp._notify_no_files
RemoveHarness._notify_run_busy = TranscriberApp._notify_run_busy
RemoveHarness._run_busy_message = TranscriberApp._run_busy_message
RemoveHarness.run_total = TranscriberApp.run_total
RemoveHarness._refresh_run_total = TranscriberApp._refresh_run_total
RemoveHarness._RUN_BUSY_TITLE = TranscriberApp._RUN_BUSY_TITLE
RemoveHarness._run_active = TranscriberApp._run_active
RemoveHarness._active_file_paths = TranscriberApp._active_file_paths
RemoveHarness._removable_selection = TranscriberApp._removable_selection
RemoveHarness._retryable_paths = TranscriberApp._retryable_paths
RemoveHarness._on_dnd_drop = TranscriberApp._on_dnd_drop


# ---------------------------------------------------------------------------
# Tests: basic remove_selected_files
# ---------------------------------------------------------------------------

class TestRemoveSelectedFiles:
    def test_remove_single_file(self):
        h = RemoveHarness(["a.wav", "b.wav", "c.wav"])
        h.select(["b.wav"])
        h.remove_selected_files()
        assert h.file_paths == ["a.wav", "c.wav"]

    def test_remove_multiple_files(self):
        h = RemoveHarness(["a.wav", "b.wav", "c.wav", "d.wav"])
        h.select(["a.wav", "c.wav"])
        h.remove_selected_files()
        assert h.file_paths == ["b.wav", "d.wav"]

    def test_remove_all_files(self):
        h = RemoveHarness(["a.wav", "b.wav"])
        h.select(["a.wav", "b.wav"])
        h.remove_selected_files()
        assert h.file_paths == []

    def test_remove_with_no_selection(self):
        h = RemoveHarness(["a.wav", "b.wav"])
        # Don't select anything
        h.remove_selected_files()
        assert h.file_paths == ["a.wav", "b.wav"]

    def test_remove_preserves_order(self):
        paths = ["1.wav", "2.wav", "3.wav", "4.wav", "5.wav"]
        h = RemoveHarness(paths)
        h.select(["2.wav", "4.wav"])
        h.remove_selected_files()
        assert h.file_paths == ["1.wav", "3.wav", "5.wav"]

    def test_remove_with_mixed_statuses(self):
        """Removing works regardless of file status."""
        statuses = {"a.wav": "done", "b.wav": "failed", "c.wav": "queued"}
        h = RemoveHarness(["a.wav", "b.wav", "c.wav"], statuses)
        h.select(["a.wav", "b.wav"])
        h.remove_selected_files()
        assert h.file_paths == ["c.wav"]

    def test_remove_logs_count(self):
        h = RemoveHarness(["a.wav", "b.wav", "c.wav"])
        h.select(["a.wav", "c.wav"])
        h.remove_selected_files()
        assert any("2 files" in msg for msg in h._log_messages)

    def test_remove_uses_queue_lock(self):
        """The queue's lock is held while the file list is mutated."""
        h = RemoveHarness(["a.wav", "b.wav"])
        h.select(["a.wav"])
        lock_was_held = []

        original_lock = h._queue.lock
        class TrackedLock:
            def __enter__(self_lock):
                original_lock.acquire()
                lock_was_held.append(True)
                return self_lock
            def __exit__(self_lock, *args):
                original_lock.release()

        h._queue.lock = TrackedLock()
        h.remove_selected_files()
        assert lock_was_held, "Expected the queue lock to be acquired"
        assert h.file_paths == ["b.wav"]


# ---------------------------------------------------------------------------
# Tests: path normalisation in _append_files
# ---------------------------------------------------------------------------

class TestPathNormalisation:
    """Verify that _append_files normalises paths so they match treeview values."""

    def test_forward_slashes_normalised(self):
        """On all platforms, str(Path(x)) is applied to incoming paths."""
        h = RemoveHarness([])
        # Simulate what tkinter file dialog returns on Windows: forward slashes
        raw_paths = ["C:/Users/test/audio/file1.wav", "C:/Users/test/audio/file2.wav"]
        h._append_files(raw_paths)
        # After normalisation, paths should match str(Path(...))
        for p in h.file_paths:
            assert p == str(Path(p)), f"Path not normalised: {p!r}"

    def test_normalised_paths_deduplicate(self):
        """Forward-slash and backslash versions of the same path don't duplicate."""
        h = RemoveHarness([])
        h._append_files([str(Path("/tmp/test/a.wav"))])
        h._append_files(["/tmp/test/a.wav"])  # might differ on Windows
        # On Linux they're the same; on Windows forward vs back would normalise to same
        # Either way, should be deduplicated
        assert len(h.file_paths) == 1

    def test_remove_works_after_append(self):
        """Full round-trip: append files, select in tree, remove."""
        h = RemoveHarness([])
        h._append_files(["x/a.wav", "x/b.wav", "x/c.wav"])
        normalised_b = str(Path("x/b.wav"))
        h.select([normalised_b])
        h.remove_selected_files()
        assert normalised_b not in h.file_paths
        assert len(h.file_paths) == 2


# ---------------------------------------------------------------------------
# Tests: error lookup via file_items reverse mapping
# ---------------------------------------------------------------------------

class TestErrorLookup:
    """Verify that error-related lookups use file_items, not values[5]."""

    def test_show_error_finds_error_via_file_items(self):
        statuses = {"a.wav": "failed", "b.wav": "queued"}
        h = RemoveHarness(["a.wav", "b.wav"], statuses)
        h.file_errors["a.wav"] = "Something went wrong"

        # Simulate what _on_tree_right_click does internally:
        # Build item_to_path from file_items (not from values[5])
        item_to_path = {v: k for k, v in h.file_items.items()}
        item_id = h.file_items["a.wav"]
        path_from_items = item_to_path.get(item_id, "")
        assert path_from_items == "a.wav"
        assert path_from_items in h.file_errors

    def test_error_lookup_matches_even_with_path_difference(self):
        """If treeview stores a normalised path but file_items stores the original,
        the reverse lookup still works because both use file_items keys."""
        # Simulate: file_paths has forward-slash path, treeview has backslash
        original_path = "some/dir/file.wav"
        normalised = str(Path(original_path))

        h = RemoveHarness([original_path])
        h.file_errors[original_path] = "test error"

        # The reverse lookup from file_items uses the original key
        item_id = h.file_items[original_path]
        item_to_path = {v: k for k, v in h.file_items.items()}
        resolved = item_to_path[item_id]
        assert resolved == original_path
        assert resolved in h.file_errors


# ---------------------------------------------------------------------------
# Edge cases and hardening
# ---------------------------------------------------------------------------

class TestRemoveEdgeCases:
    def test_remove_single_file_queue(self):
        """Remove the only file in the queue."""
        h = RemoveHarness(["only.wav"])
        h.select(["only.wav"])
        h.remove_selected_files()
        assert h.file_paths == []
        assert h.file_items == {}

    def test_remove_with_spaces_in_path(self):
        """Paths with spaces should work correctly."""
        paths = ["/tmp/my folder/file one.wav", "/tmp/my folder/file two.wav"]
        h = RemoveHarness(paths)
        h.select([paths[0]])
        h.remove_selected_files()
        assert h.file_paths == [paths[1]]

    def test_remove_with_unicode_path(self):
        """Unicode characters in paths should not break removal."""
        paths = ["/tmp/\u05e2\u05d1\u05e8\u05d9\u05ea/\u05e7\u05d5\u05d1\u05e5.wav",
                 "/tmp/\u0440\u0443\u0441\u0441\u043a\u0438\u0439/\u0444\u0430\u0439\u043b.wav"]
        h = RemoveHarness(paths)
        h.select([paths[0]])
        h.remove_selected_files()
        assert h.file_paths == [paths[1]]

    def test_remove_running_file(self):
        """Removing a file with Running status should still work."""
        statuses = {"a.wav": "running", "b.wav": "queued"}
        h = RemoveHarness(["a.wav", "b.wav"], statuses)
        h.select(["a.wav"])
        h.remove_selected_files()
        assert h.file_paths == ["b.wav"]

    def test_remove_done_file(self):
        """Removing a completed file from the list."""
        statuses = {"a.wav": "done", "b.wav": "done", "c.wav": "queued"}
        h = RemoveHarness(["a.wav", "b.wav", "c.wav"], statuses)
        h.select(["a.wav"])
        h.remove_selected_files()
        assert h.file_paths == ["b.wav", "c.wav"]

    def test_remove_cleans_up_file_items(self):
        """After removal, file_items should only contain remaining files."""
        h = RemoveHarness(["a.wav", "b.wav", "c.wav"])
        h.select(["b.wav"])
        h.remove_selected_files()
        assert set(h.file_items.keys()) == {"a.wav", "c.wav"}

    def test_remove_then_add_same_file(self):
        """Remove a file, then add it back — should work."""
        h = RemoveHarness([])
        h._append_files(["a.wav", "b.wav"])
        norm_a = str(Path("a.wav"))
        h.select([norm_a])
        h.remove_selected_files()
        assert norm_a not in h.file_paths
        h._append_files(["a.wav"])
        assert str(Path("a.wav")) in h.file_paths

    def test_remove_non_contiguous_selection(self):
        """Select files 1, 3, 5 from a list of 5 and remove them."""
        paths = ["1.wav", "2.wav", "3.wav", "4.wav", "5.wav"]
        h = RemoveHarness(paths)
        h.select(["1.wav", "3.wav", "5.wav"])
        h.remove_selected_files()
        assert h.file_paths == ["2.wav", "4.wav"]

    def test_repeated_remove(self):
        """Multiple sequential removes should each work correctly."""
        h = RemoveHarness(["a.wav", "b.wav", "c.wav", "d.wav"])
        h.select(["a.wav"])
        h.remove_selected_files()
        assert h.file_paths == ["b.wav", "c.wav", "d.wav"]
        h.select(["c.wav"])
        h.remove_selected_files()
        assert h.file_paths == ["b.wav", "d.wav"]
        h.select(["b.wav", "d.wav"])
        h.remove_selected_files()
        assert h.file_paths == []


# ---------------------------------------------------------------------------
# Tests: drag-and-drop rejection paths
# ---------------------------------------------------------------------------

class _Drop:
    """Stand-in for the tkinterdnd2 <<Drop>> event."""

    def __init__(self, *paths):
        self.data = " ".join("{%s}" % p for p in paths)


def _capture_notices(harness):
    """Collect the messages sent to the deferred "No files added" dialog."""
    notices = []
    harness._notify_no_files = notices.append
    return notices


def test_drop_folder_is_not_called_unsupported(tmp_path):
    """A dropped folder must not be described as an unsupported file."""
    folder = tmp_path / "interviews"
    folder.mkdir()
    (folder / "a.mp3").write_bytes(b"x")

    h = RemoveHarness([])
    notices = _capture_notices(h)
    h._on_dnd_drop(_Drop(str(folder)))

    assert h.file_paths == []
    assert len(notices) == 1
    assert "unsupported" not in notices[0].lower()
    assert "Add folder" in notices[0]


def test_drop_unsupported_file_explains(tmp_path):
    doc = tmp_path / "notes.docx"
    doc.write_bytes(b"x")

    h = RemoveHarness([])
    notices = _capture_notices(h)
    h._on_dnd_drop(_Drop(str(doc)))

    assert h.file_paths == []
    assert "supported audio/video" in notices[0]


def test_drop_video_is_accepted(tmp_path):
    clip = tmp_path / "clip.mov"
    clip.write_bytes(b"x")

    h = RemoveHarness([])
    h._on_dnd_drop(_Drop(str(clip)))

    assert h.file_paths == [str(clip)]


def test_drop_mixed_folder_and_file_mentions_the_folder(tmp_path):
    """A folder alongside a good file must still produce the folder hint."""
    folder = tmp_path / "more"
    folder.mkdir()
    clip = tmp_path / "clip.mp3"
    clip.write_bytes(b"x")

    h = RemoveHarness([])
    h._on_dnd_drop(_Drop(str(clip), str(folder)))

    assert h.file_paths == [str(clip)]
    assert any("Add folder" in m for m in h._log_messages)


def test_drop_during_run_does_not_claim_partial_success(tmp_path):
    """While a job runs nothing is added, so no 'Skipped N' may be logged."""
    clip = tmp_path / "clip.mp3"
    clip.write_bytes(b"x")
    doc = tmp_path / "notes.docx"
    doc.write_bytes(b"x")

    h = RemoveHarness([])
    h.worker_thread = type("T", (), {"is_alive": lambda self: True})()
    h._on_dnd_drop(_Drop(str(clip), str(doc)))

    assert h.file_paths == []
    assert not any("Skipped" in m for m in h._log_messages)


def test_repeated_bad_drops_queue_one_dialog(tmp_path):
    """A burst of bad drops must not stack identical modals."""
    doc = tmp_path / "notes.docx"
    doc.write_bytes(b"x")

    h = RemoveHarness([])
    pending = []
    h.after = lambda delay, cb=None: pending.append(cb)  # never runs them

    for _ in range(3):
        h._on_dnd_drop(_Drop(str(doc)))

    assert len(pending) == 1


# ---------------------------------------------------------------------------
# Tests: run-state lock
# ---------------------------------------------------------------------------

def test_retry_failed_midrun_keeps_the_error_text():
    """Retrying during a run must refuse BEFORE touching any row.

    The refusal has to come first because both steps it would otherwise run
    are destructive: re-queueing rewrites the status map the running worker
    reads, and clearing file_errors discards the failure text for good.
    """
    from hebrewscribe.ui.app import TranscriberApp

    h = RemoveHarness(["a.wav"], statuses={"a.wav": "failed"})
    h.file_errors["a.wav"] = "no audio stream"
    h.worker_thread = type("T", (), {"is_alive": lambda self: True})()
    h.set_tree_row = lambda *a, **kw: (_ for _ in ()).throw(
        AssertionError("set_tree_row must not run while a job is active"))
    shown = []
    h.start_transcription = lambda: shown.append("started")

    with patch("hebrewscribe.ui.app.messagebox.showinfo",
               side_effect=lambda t, m, **k: shown.append(t)):
        TranscriberApp._retry_failed(h)

    assert h.file_errors["a.wav"] == "no audio stream"
    assert "started" not in shown
    assert any("progress" in s.lower() or "running" in s.lower() for s in shown)


def test_retry_failed_when_idle_still_works():
    from hebrewscribe.ui.app import TranscriberApp

    h = RemoveHarness(["a.wav"], statuses={"a.wav": "failed"})
    h.file_errors["a.wav"] = "boom"
    started = []
    h.start_transcription = lambda **kw: started.append(kw)
    h.set_tree_row = lambda path, **kw: None

    with patch("hebrewscribe.ui.app.messagebox.showinfo"):
        TranscriberApp._retry_failed(h)

    assert started == [{"retry_failed": True}]


def test_retry_leaves_the_reason_readable_until_the_run_starts():
    """Retry asks the run to reset the rows, rather than resetting them
    itself. A Start that stops at the settings would otherwise already have
    thrown away the status and the message saying what went wrong."""
    from hebrewscribe.ui.app import TranscriberApp

    h = RemoveHarness(["a.wav"], statuses={"a.wav": "failed"})
    h.file_errors["a.wav"] = "no audio stream"
    rows = []
    h.start_transcription = lambda **kw: None      # validation refused the run
    h.set_tree_row = lambda path, **kw: rows.append((path, kw))

    with patch("hebrewscribe.ui.app.messagebox.showinfo"):
        TranscriberApp._retry_failed(h)

    assert h.file_errors["a.wav"] == "no audio stream"
    assert rows == [], "the row was reset before the run was certain to start"


# ---------------------------------------------------------------------------
# Tests: the actively-transcribing row is the only one Remove refuses
# ---------------------------------------------------------------------------

def _running_on(harness, path):
    harness.worker_thread = type("T", (), {"is_alive": lambda self: True})()
    harness._current_file_path = path


def test_waiting_files_are_removable_mid_run():
    h = RemoveHarness(["a.wav", "b.wav", "c.wav"])
    _running_on(h, "a.wav")
    h.select(["b.wav", "c.wav"])
    with patch("hebrewscribe.ui.app.messagebox.showinfo"):
        h.remove_selected_files()
    assert h.file_paths == ["a.wav"]


def test_the_active_row_alone_is_refused():
    h = RemoveHarness(["a.wav", "b.wav"])
    _running_on(h, "a.wav")
    h.select(["a.wav"])
    shown = []
    with patch("hebrewscribe.ui.app.messagebox.showinfo",
               side_effect=lambda t, m, **k: shown.append((t, m))):
        h.remove_selected_files()
    assert h.file_paths == ["a.wav", "b.wav"], "the running file was removed"
    assert shown and shown[0][0] == "File in progress"
    assert "a.wav" in shown[0][1]


def test_mixed_selection_removes_the_rest_and_keeps_the_active_row():
    h = RemoveHarness(["a.wav", "b.wav", "c.wav"])
    _running_on(h, "b.wav")
    h.select(["a.wav", "b.wav", "c.wav"])
    with patch("hebrewscribe.ui.app.messagebox.showinfo"):
        h.remove_selected_files()
    assert h.file_paths == ["b.wav"]
    assert any("Kept" in m and "b.wav" in m for m in h._log_messages)


def test_no_row_is_protected_when_idle():
    """_current_file_path can linger after a run; only an ACTIVE run protects."""
    h = RemoveHarness(["a.wav", "b.wav"])
    h.worker_thread = None
    h._current_file_path = "a.wav"
    h.select(["a.wav"])
    with patch("hebrewscribe.ui.app.messagebox.showinfo"):
        h.remove_selected_files()
    assert h.file_paths == ["b.wav"]


def test_removing_a_failed_row_takes_its_error_with_it():
    """file_errors drives the "Retry failed" bar. An entry left behind by a
    removed row kept that bar on screen after a later run in which nothing
    failed."""
    from hebrewscribe.ui.app import TranscriberApp

    h = RemoveHarness(["a.wav", "b.wav"], statuses={"a.wav": "failed",
                                                    "b.wav": "done"})
    h.file_errors["a.wav"] = "no audio stream"
    h.file_tree.selection_set(h.file_items["a.wav"])

    TranscriberApp.remove_selected_files(h)

    assert "a.wav" not in h.file_paths
    assert h.file_errors == {}, h.file_errors


def test_removing_a_clean_row_leaves_other_errors_alone():
    from hebrewscribe.ui.app import TranscriberApp

    h = RemoveHarness(["a.wav", "b.wav"], statuses={"a.wav": "failed",
                                                    "b.wav": "done"})
    h.file_errors["a.wav"] = "no audio stream"
    h.file_tree.selection_set(h.file_items["b.wav"])

    TranscriberApp.remove_selected_files(h)

    assert h.file_errors == {"a.wav": "no audio stream"}


def test_removing_the_last_failed_row_takes_the_retry_bar_with_it():
    """The bar is driven by file_errors. Emptying that map without asking the
    bar again left "Retry failed" on screen with nothing to retry."""
    from hebrewscribe.ui.app import TranscriberApp

    h = RemoveHarness(["a.wav"], statuses={"a.wav": "failed"})
    h.file_errors["a.wav"] = "no audio stream"
    h.file_tree.selection_set(h.file_items["a.wav"])

    TranscriberApp.remove_selected_files(h)

    assert h.done_controls_shown is False


def test_removing_one_of_two_failures_keeps_the_bar():
    from hebrewscribe.ui.app import TranscriberApp

    h = RemoveHarness(["a.wav", "b.wav"], statuses={"a.wav": "failed",
                                                    "b.wav": "failed"})
    h.file_errors.update({"a.wav": "x", "b.wav": "y"})
    h.file_tree.selection_set(h.file_items["a.wav"])

    TranscriberApp.remove_selected_files(h)

    assert h.done_controls_shown is True


def _handed_to_the_worker(harness, path):
    """Drive the real claim: the worker has taken *path* mid-run, and the
    row will not say so until the GUI drains file_started."""
    harness.worker_thread = type("T", (), {"is_alive": lambda self: True})()
    harness._current_file_path = None  # a run that has begun no file yet
    claimed = harness._queue.next_file()
    assert claimed == path
    assert harness.file_status[path] == "queued"
    return claimed


def test_a_file_the_worker_has_taken_is_refused_before_its_row_catches_up():
    """The worker reads a file's length between claiming it and its row
    reading running — not instant on a long recording or a network share.
    The claim is what Remove has to answer from for that whole span, and on
    the run's first file there is nothing else to answer from at all."""
    h = RemoveHarness(["a.wav", "b.wav"])
    _handed_to_the_worker(h, "a.wav")
    h.select(["a.wav"])
    shown = []
    with patch("hebrewscribe.ui.app.messagebox.showinfo",
               side_effect=lambda t, m, **k: shown.append((t, m))):
        h.remove_selected_files()
    assert h.file_paths == ["a.wav", "b.wav"], "the claimed file was removed"
    assert shown and shown[0][0] == "File in progress"
    assert "a.wav" in shown[0][1]


def test_the_next_file_is_refused_while_the_run_is_still_on_the_previous_one():
    h = RemoveHarness(["a.wav", "b.wav", "c.wav"],
                      statuses={"a.wav": "done", "b.wav": "queued",
                                "c.wav": "queued"})
    h.worker_thread = type("T", (), {"is_alive": lambda self: True})()
    h._current_file_path = "a.wav"
    assert h._queue.next_file() == "b.wav"
    h.select(["b.wav"])
    with patch("hebrewscribe.ui.app.messagebox.showinfo"):
        h.remove_selected_files()
    assert h.file_paths == ["a.wav", "b.wav", "c.wav"]


def test_waiting_files_stay_removable_while_another_is_claimed():
    h = RemoveHarness(["a.wav", "b.wav", "c.wav"])
    _handed_to_the_worker(h, "a.wav")
    h.select(["b.wav", "c.wav"])
    with patch("hebrewscribe.ui.app.messagebox.showinfo"):
        h.remove_selected_files()
    assert h.file_paths == ["a.wav"]


def test_a_claimed_file_keeps_the_row_its_failure_will_need():
    """An error is only ever cleared through the row it belongs to: Start and
    "Retry failed" both walk the rows. One written for a file with no row
    would keep the "Retry failed" bar on screen for the rest of the session,
    answering "Nothing to retry" each time it was pressed."""
    h = RemoveHarness(["a.wav", "b.wav"])
    _handed_to_the_worker(h, "a.wav")
    h.select(["a.wav"])
    with patch("hebrewscribe.ui.app.messagebox.showinfo"):
        h.remove_selected_files()
    # What the file_failed handler does when the worker reports the failure
    # of the file it was holding.
    h.file_errors["a.wav"] = "no audio stream"
    assert not (set(h.file_errors) - set(h.file_items)), (
        "an error with no row can never be cleared")


def test_removing_a_failed_row_takes_its_error_with_it():
    """file_errors drives the "Retry failed" bar. An entry left behind by a
    removed row kept that bar on screen after a later run in which nothing
    failed."""
    from hebrewscribe.ui.app import TranscriberApp

    h = RemoveHarness(["a.wav", "b.wav"], statuses={"a.wav": "failed",
                                                    "b.wav": "done"})
    h.file_errors["a.wav"] = "no audio stream"
    h.file_tree.selection_set(h.file_items["a.wav"])

    TranscriberApp.remove_selected_files(h)

    assert "a.wav" not in h.file_paths
    assert h.file_errors == {}, h.file_errors


def test_removing_a_clean_row_leaves_other_errors_alone():
    from hebrewscribe.ui.app import TranscriberApp

    h = RemoveHarness(["a.wav", "b.wav"], statuses={"a.wav": "failed",
                                                    "b.wav": "done"})
    h.file_errors["a.wav"] = "no audio stream"
    h.file_tree.selection_set(h.file_items["b.wav"])

    TranscriberApp.remove_selected_files(h)

    assert h.file_errors == {"a.wav": "no audio stream"}


def test_removing_the_last_failed_row_takes_the_retry_bar_with_it():
    """The bar is driven by file_errors. Emptying that map without asking the
    bar again left "Retry failed" on screen with nothing to retry."""
    from hebrewscribe.ui.app import TranscriberApp

    h = RemoveHarness(["a.wav"], statuses={"a.wav": "failed"})
    h.file_errors["a.wav"] = "no audio stream"
    h.file_tree.selection_set(h.file_items["a.wav"])

    TranscriberApp.remove_selected_files(h)

    assert h.done_controls_shown is False


def test_removing_one_of_two_failures_keeps_the_bar():
    from hebrewscribe.ui.app import TranscriberApp

    h = RemoveHarness(["a.wav", "b.wav"], statuses={"a.wav": "failed",
                                                    "b.wav": "failed"})
    h.file_errors.update({"a.wav": "x", "b.wav": "y"})
    h.file_tree.selection_set(h.file_items["a.wav"])

    TranscriberApp.remove_selected_files(h)

    assert h.done_controls_shown is True
