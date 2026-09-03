"""Unit tests for incremental run (append-and-continue) feature.

Tests exercise _count_by_status(), _update_contextual_banner(),
start_transcription() queued-only behavior, session stats accumulation, the
model-policy config migration, and the first-use download prompt — all without
requiring a real Tk instance.
"""

import threading
from pathlib import Path
from unittest.mock import patch

import pytest

# Reuse the MockTreeview from reorder tests
from tests.ui.test_app_reorder import MockTreeview
from tests.helpers import (install_collapsed_reveal, install_file_queue,
                           install_row_images)


# ---------------------------------------------------------------------------
# Minimal harness mimicking TranscriberApp for incremental run logic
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


class _FakeVar:
    def __init__(self, value=""):
        self._value = value

    def get(self):
        return self._value

    def set(self, value):
        self._value = value


class _FakeProgress:
    def __init__(self):
        self._cfg = {"value": 0, "maximum": 100, "mode": "determinate"}

    def __setitem__(self, key, value):
        self._cfg[key] = value

    def __getitem__(self, key):
        return self._cfg[key]

    def config(self, **kw):
        self._cfg.update(kw)

    def configure(self, **kw):
        self.config(**kw)

    def start(self, interval=50):
        pass

    def stop(self):
        pass


class _FakeTaskbar:
    TBPF_NORMAL = 2
    TBPF_ERROR = 4
    TBPF_PAUSED = 8
    TBPF_INDETERMINATE = 1

    def set_state(self, s):
        pass

    def set_progress(self, v, m):
        pass

    def clear(self):
        pass


class _FakeNotebook:
    def select(self, idx=None):
        pass


class _FakeText:
    def delete(self, *a):
        pass

    def insert(self, *a):
        pass

    def configure(self, **kw):
        pass


class _FakeSleepInhibitor:
    def acquire(self):
        pass

    def release(self):
        pass


class _FakeFrame:
    def winfo_manager(self):
        return ""

    def pack(self, **kw):
        pass

    def pack_forget(self):
        pass

    def configure(self, **kw):
        pass


class IncrementalHarness:
    """Mimics the subset of TranscriberApp needed by incremental run logic."""

    # Minimal class-level attributes that _count_by_status / banner need
    APP_TITLE = "HebrewScribe"

    def __init__(self, paths, statuses=None):
        if statuses is None:
            statuses = {p: "queued" for p in paths}
        # The queue holds the statuses, because that is where the app reads
        # them; the rows below are drawn from it.
        install_file_queue(self, paths, statuses)
        self.file_items = {}
        self.file_tree = MockTreeview()
        self.worker_thread = None
        self.file_durations = {}
        self.file_errors = {}
        self._tree_progress = {}

        # Banner state tracking
        self._banner_last_state = "idle"
        self._last_banner_text = ""
        self._last_banner_state = "idle"

        # Buttons
        self.start_button = _FakeBtn()

        # Taskbar
        self._taskbar = _FakeTaskbar()

        # Session stats
        self._session_audio_total = 0.0
        self._session_wall_total = 0.0
        self._session_done_count = 0
        self._session_failed_count = 0
        self._session_run_count = 0

        # Batch stats
        self._batch_audio_done = 0.0

        self._build_tree()

    def _build_tree(self):
        self.file_tree._items.clear()
        self.file_tree._children.clear()
        self.file_tree._counter = 0
        self.file_items.clear()
        for idx, path in enumerate(self.file_paths):
            status = self.file_status.get(path, "queued")
            ordinal = idx + 1
            item_id = self.file_tree.insert(
                "", "end", text=path.split("/")[-1],
                values=("", status, ""), tags=(status,)
            )
            self.file_items[path] = item_id

    def title(self, text):
        self._title = text

    def _update_banner(self, state, text=""):
        self._last_banner_state = state
        self._last_banner_text = text
        self._banner_last_state = state

    def _apply_app_state(self, state, **kwargs):
        self._last_banner_state = state

    def refresh_file_tree(self):
        self._build_tree()

    def update_overall_summary(self, **kw):
        pass

    def _check_readiness(self):
        pass

    def _update_statusbar_file_info(self):
        pass


# Bind real methods from app module for testing.
# We bind them onto IncrementalHarness so self._count_by_status() works
# when called internally by _update_contextual_banner.
from hebrewscribe.ui.app import TranscriberApp

IncrementalHarness._count_by_status = TranscriberApp._count_by_status
IncrementalHarness._update_contextual_banner = TranscriberApp._update_contextual_banner

# Keep standalone references for direct calls in tests
_count_by_status = TranscriberApp._count_by_status
_update_contextual_banner = TranscriberApp._update_contextual_banner
_build_completion_stats = TranscriberApp._build_completion_stats


# ---------------------------------------------------------------------------
# Tests: _count_by_status
# ---------------------------------------------------------------------------

class TestCountByStatus:
    def test_all_queued(self):
        h = IncrementalHarness(["a.wav", "b.wav", "c.wav"])
        counts = _count_by_status(h)
        assert counts == {"queued": 3, "done": 0, "failed": 0, "running": 0, "cancelled": 0}

    def test_mixed_statuses(self):
        h = IncrementalHarness(
            ["a.wav", "b.wav", "c.wav", "d.wav"],
            {"a.wav": "done", "b.wav": "done", "c.wav": "failed", "d.wav": "queued"}
        )
        counts = _count_by_status(h)
        assert counts == {"queued": 1, "done": 2, "failed": 1, "running": 0, "cancelled": 0}

    def test_all_done(self):
        h = IncrementalHarness(
            ["a.wav", "b.wav"],
            {"a.wav": "done", "b.wav": "done"}
        )
        counts = _count_by_status(h)
        assert counts == {"queued": 0, "done": 2, "failed": 0, "running": 0, "cancelled": 0}

    def test_empty_queue(self):
        h = IncrementalHarness([])
        counts = _count_by_status(h)
        assert counts == {"queued": 0, "done": 0, "failed": 0, "running": 0, "cancelled": 0}

    def test_with_running(self):
        h = IncrementalHarness(
            ["a.wav", "b.wav"],
            {"a.wav": "running", "b.wav": "queued"}
        )
        counts = _count_by_status(h)
        assert counts == {"queued": 1, "done": 0, "failed": 0, "running": 1, "cancelled": 0}

    def test_with_cancelled(self):
        h = IncrementalHarness(
            ["a.wav", "b.wav", "c.wav"],
            {"a.wav": "done", "b.wav": "cancelled", "c.wav": "queued"}
        )
        counts = _count_by_status(h)
        assert counts == {"queued": 1, "done": 1, "failed": 0, "running": 0, "cancelled": 1}


# ---------------------------------------------------------------------------
# Tests: _update_contextual_banner
# ---------------------------------------------------------------------------

class TestUpdateContextualBanner:
    def test_a_queue_waiting_to_start_carries_no_banner(self):
        h = IncrementalHarness(["a.wav", "b.wav"])
        _update_contextual_banner(h)
        # A queue waiting to be started is not a run state: the plan card
        # states what it holds, and the button states what a press does.
        assert h._last_banner_state == "idle"
        assert h._last_banner_text == ""
        assert "Start transcription" in h.start_button.text

    def test_done_plus_queued_shows_continue(self):
        h = IncrementalHarness(
            ["a.wav", "b.wav", "c.wav"],
            {"a.wav": "done", "b.wav": "queued", "c.wav": "queued"}
        )
        _update_contextual_banner(h)
        assert h._last_banner_state == "idle"
        assert h._last_banner_text == ""
        assert "Continue" in h.start_button.text
        assert "2" in h.start_button.text

    def test_cancelled_counts_toward_continue(self):
        h = IncrementalHarness(
            ["a.wav", "b.wav", "c.wav"],
            {"a.wav": "done", "b.wav": "cancelled", "c.wav": "queued"}
        )
        _update_contextual_banner(h)
        assert h._last_banner_state == "idle"
        assert h._last_banner_text == ""
        assert "Continue" in h.start_button.text
        assert "2" in h.start_button.text

    def test_all_done_no_change(self):
        h = IncrementalHarness(
            ["a.wav", "b.wav"],
            {"a.wav": "done", "b.wav": "done"}
        )
        # Set a known state first
        h._last_banner_state = "complete"
        h._last_banner_text = "Completed: 2 files"
        _update_contextual_banner(h)
        # Should not change (pass branch)
        assert h._last_banner_state == "complete"

    def test_failed_plus_queued_shows_continue(self):
        h = IncrementalHarness(
            ["a.wav", "b.wav", "c.wav"],
            {"a.wav": "failed", "b.wav": "queued", "c.wav": "queued"}
        )
        _update_contextual_banner(h)
        assert h._last_banner_state == "idle"
        assert h._last_banner_text == ""
        assert "Continue" in h.start_button.text

    def test_empty_queue_goes_idle(self):
        h = IncrementalHarness([])
        _update_contextual_banner(h)
        assert h._last_banner_state == "idle"

    def test_a_queue_with_nothing_left_to_run_says_start(self):
        """The label names what a press would do. With every row finished
        there is nothing to continue with, however the queue got there —
        removing the last cancelled row is one way."""
        h = IncrementalHarness(["a.wav", "b.wav"],
                               {"a.wav": "done", "b.wav": "done"})
        h.start_button.text = "  Continue (1 file)  "
        _update_contextual_banner(h)
        assert h.start_button.text.strip() == "Start transcription"

    def test_a_queue_left_holding_failures_says_start_too(self):
        h = IncrementalHarness(["a.wav", "b.wav"],
                               {"a.wav": "done", "b.wav": "failed"})
        h.start_button.text = "  Continue (2 files)  "
        _update_contextual_banner(h)
        assert h.start_button.text.strip() == "Start transcription"

    def test_skipped_during_active_run(self):
        """Banner should not change while worker is alive."""
        h = IncrementalHarness(["a.wav"])
        h._last_banner_state = "running"
        # Simulate a live worker thread
        h.worker_thread = threading.Thread(target=lambda: None)
        h.worker_thread.start()
        h.worker_thread.join()
        # Thread finished but is_alive() may still be True briefly;
        # use a mock that pretends to be alive
        class _FakeAliveThread:
            def is_alive(self):
                return True
        h.worker_thread = _FakeAliveThread()
        _update_contextual_banner(h)
        # Should not have changed
        assert h._last_banner_state == "running"


# ---------------------------------------------------------------------------
# Tests: session stats accumulation
# ---------------------------------------------------------------------------

class TestSessionStats:
    def test_single_run_no_session_prefix(self):
        h = IncrementalHarness([])
        h._batch_audio_done = 600.0  # 10 minutes audio
        h._session_run_count = 1
        stats = _build_completion_stats(h, wall_seconds=100.0, done=3, failed=0)
        assert "Session:" not in stats
        assert "Audio:" in stats
        assert "Speed:" in stats

    def test_multi_run_shows_session(self):
        h = IncrementalHarness([])
        h._batch_audio_done = 300.0
        h._session_audio_total = 900.0  # 15 min total across session
        h._session_wall_total = 180.0   # 3 min wall total
        h._session_run_count = 3
        stats = _build_completion_stats(h, wall_seconds=60.0, done=1, failed=0)
        assert "Session:" in stats
        # Session stats should show the cumulative values
        assert "15:00" in stats  # 900 seconds = 15:00

    def test_session_reset_on_clear(self):
        h = IncrementalHarness(["a.wav"])
        h._session_audio_total = 500.0
        h._session_wall_total = 100.0
        h._session_done_count = 5
        h._session_failed_count = 1
        h._session_run_count = 2
        # Simulate what clear_files does
        h._session_audio_total = 0.0
        h._session_wall_total = 0.0
        h._session_done_count = 0
        h._session_failed_count = 0
        h._session_run_count = 0
        assert h._session_audio_total == 0.0
        assert h._session_run_count == 0


# ---------------------------------------------------------------------------
# Tests: start_transcription queued-only behavior
# ---------------------------------------------------------------------------

class TestStartQueuesOnly:
    def test_start_counts_only_queued(self):
        """Verify _count_by_status returns correct count when Done files present."""
        h = IncrementalHarness(
            ["a.wav", "b.wav", "c.wav", "d.wav", "e.wav"],
            {"a.wav": "done", "b.wav": "done", "c.wav": "done",
             "d.wav": "queued", "e.wav": "queued"}
        )
        counts = _count_by_status(h)
        assert counts["queued"] == 2
        assert counts["done"] == 3

    def test_no_queued_files_detected(self):
        """When all files are Done, queued count should be 0."""
        h = IncrementalHarness(
            ["a.wav", "b.wav"],
            {"a.wav": "done", "b.wav": "done"}
        )
        counts = _count_by_status(h)
        assert counts["queued"] == 0

    def test_failed_not_counted_as_queued(self):
        h = IncrementalHarness(
            ["a.wav", "b.wav"],
            {"a.wav": "failed", "b.wav": "done"}
        )
        counts = _count_by_status(h)
        assert counts["queued"] == 0
        assert counts["failed"] == 1


# ---------------------------------------------------------------------------
# _append_files works while a run is active: the run reads its own count off
# the queue, so a file arriving mid-batch joins the total
# ---------------------------------------------------------------------------

class _AliveThread:
    @staticmethod
    def is_alive():
        return True


class _AppendHost:
    """The subset of TranscriberApp that _append_files touches."""

    def __init__(self):
        from hebrewscribe.core.session import FileQueue
        self.worker_thread = _AliveThread()
        self._queue = FileQueue()
        self.logged = []
        self._run_locked = True
        self._no_files_notice_pending = False
        self.notices = []
        self.file_durations = {}
        self.output_dir_var = _FakeVar("")
        self._current_file_total = 0
        self.refreshed = 0
        self._result_card_edge = _NotPacked()

    @property
    def file_paths(self):
        return list(self._queue.paths)

    def log(self, msg):
        self.logged.append(msg)

    def bell(self):
        pass

    def _notify_no_files(self, message, title="No files added"):
        self.notices.append((title, message))

    def refresh_file_tree(self):
        self.refreshed += 1

    def update_overall_summary(self):
        pass

    def _update_contextual_banner(self):
        pass

    def _update_queue_button_state(self):
        pass

    def _probe_durations_bg(self, paths):
        pass

    def _note_phase(self, phase):
        pass

    def _update_stop_button_visibility(self):
        pass

    def _refresh_run_subtitle(self):
        pass

    def _refresh_queue_subtitle(self, added=0):
        pass

    def _hide_result_card(self):
        self._result_card_edge = _NotPacked()

    _run_active = None       # bound below
    run_total = None
    _refresh_run_total = None


class _NotPacked:
    @staticmethod
    def winfo_manager():
        return ""


def _append_host():
    from hebrewscribe.ui.app import TranscriberApp
    _AppendHost._run_active = TranscriberApp._run_active
    _AppendHost.run_total = TranscriberApp.run_total
    _AppendHost._refresh_run_total = TranscriberApp._refresh_run_total
    return _AppendHost()


def test_files_may_be_added_while_a_run_is_going(monkeypatch):
    monkeypatch.setattr("threading.Thread", lambda **kw: _NoThread())
    host = _append_host()
    host._queue.add("already.mp3")
    assert TranscriberApp._append_files(host, ["x.mp3"]) == 1
    assert "x.mp3" in host.file_paths
    # Nothing refuses it, so nothing announces a refusal.
    assert host.notices == []
    assert not any("running" in m.lower() for m in host.logged)


def test_a_file_added_mid_run_joins_the_run_s_total(monkeypatch):
    """The point of the change: the denominator recounts instead of quoting
    the queue as it stood at Start."""
    monkeypatch.setattr("threading.Thread", lambda **kw: _NoThread())
    host = _append_host()
    host._queue.add("a.mp3")
    host._queue.next_file()          # the run takes it
    host._refresh_run_total()
    assert host._current_file_total == 1
    TranscriberApp._append_files(host, ["b.mp3"])
    assert host._current_file_total == 2


class _NoThread:
    def start(self):
        pass


# ---------------------------------------------------------------------------
# First-use download prompt: reclaiming the space a superseded model holds
# ---------------------------------------------------------------------------

class _DownloadHost:
    """The subset of TranscriberApp the download prompt reads."""

    def __init__(self, label, spec, confirmed=None, source="local"):
        self.model_var = _FakeVar(label)
        self.model_map = {label: spec}
        # Where the offered model comes from is recorded beside the label,
        # as the model list records it — never read back off the label.
        self.model_sources = {label: source}
        self.config_data = {"download_confirmed_models": list(confirmed or [])}
        self.asked = []
        self.answer = True
        self.logged = []

    def log(self, message, level="info", **kwargs):
        self.logged.append((level, message))

    def _ask_first_download(self, friendly, size_str, superseded):
        self.asked.append((friendly, size_str, superseded))
        return self.answer


def _bind_download_methods():
    from hebrewscribe.ui.app import TranscriberApp
    for name in ("_confirm_first_download", "_superseded_on_disk",
                 "_remove_superseded"):
        setattr(_DownloadHost, name, getattr(TranscriberApp, name))


_bind_download_methods()

TURBO = "ivrit-ai/whisper-large-v3-turbo-ct2"
TURBO_HUB_LABEL = "★ ivrit-ai turbo v3 [hub] — Hebrew · 1.6 GB"
OLD_SPEC = "ivrit-ai/whisper-large-v3-ct2"


class TestConfirmFirstDownload:
    def test_a_cached_model_is_never_announced(self):
        host = _DownloadHost("ivrit-ai turbo v3 [local] — Hebrew · 1.6 GB", TURBO)
        assert host._confirm_first_download() is True
        assert host.asked == []

    def test_asks_once_per_model_then_stays_quiet(self):
        host = _DownloadHost(TURBO_HUB_LABEL, TURBO, source="hub")
        with patch("hebrewscribe.ui.app.cached_model_dir", return_value=None):
            assert host._confirm_first_download() is True
            assert host._confirm_first_download() is True
        assert len(host.asked) == 1
        assert host.config_data["download_confirmed_models"] == [TURBO]

    def test_declining_leaves_the_model_unconfirmed(self):
        host = _DownloadHost(TURBO_HUB_LABEL, TURBO, source="hub")
        host.answer = False
        with patch("hebrewscribe.ui.app.cached_model_dir", return_value=None):
            assert host._confirm_first_download() is False
        assert host.config_data["download_confirmed_models"] == []

    def test_passes_the_name_and_size_through(self):
        host = _DownloadHost(TURBO_HUB_LABEL, TURBO, source="hub")
        with patch("hebrewscribe.ui.app.cached_model_dir", return_value=None):
            host._confirm_first_download()
        friendly, size_str, superseded = host.asked[0]
        assert friendly == "ivrit-ai turbo v3"
        assert size_str == "1.6 GB"
        assert superseded == []

    def test_offers_a_superseded_model_for_removal(self):
        host = _DownloadHost(TURBO_HUB_LABEL, TURBO, source="hub")
        fake_dir = Path("/cache/models--ivrit-ai--whisper-large-v3-ct2")
        with patch("hebrewscribe.ui.app.cached_model_dir",
                   side_effect=lambda spec: fake_dir if spec == OLD_SPEC else None), \
             patch("hebrewscribe.ui.app.dir_size_bytes", return_value=3_087_280_000):
            host._confirm_first_download()
        superseded = host.asked[0][2]
        assert [e["spec"] for e in superseded] == [OLD_SPEC]
        assert superseded[0]["name"] == "ivrit-ai large-v3"
        assert superseded[0]["bytes"] == 3_087_280_000

    def test_a_user_managed_model_is_never_offered_for_removal(self):
        """cached_model_dir reports nothing outside a known cache root."""
        host = _DownloadHost(TURBO_HUB_LABEL, TURBO, source="hub")
        with patch("hebrewscribe.ui.app.cached_model_dir", return_value=None):
            host._confirm_first_download()
        assert host.asked[0][2] == []


class TestConfirmAGivenModel:
    """Dictation names the model it is about to load, and the answer comes
    from the disk: the list on screen can be describing another engine\'s copy
    of the same model."""

    OPENAI_LABEL = "large [local] \u2014 Multilingual \u00b7 3.1 GB"
    LARGE_V3 = "Systran/faster-whisper-large-v3"

    def test_a_model_not_on_disk_is_announced_whatever_the_label_says(self):
        host = _DownloadHost(self.OPENAI_LABEL, "large")
        with patch("hebrewscribe.ui.app.cached_model_dir", return_value=None):
            assert host._confirm_first_download(self.LARGE_V3) is True
        friendly, size_str, _superseded = host.asked[0]
        assert friendly == "whisper large-v3"
        assert size_str == "3.1 GB"
        assert host.config_data["download_confirmed_models"] == [self.LARGE_V3]

    def test_a_model_already_in_the_cache_is_never_announced(self):
        host = _DownloadHost(self.OPENAI_LABEL, "large")
        cached = Path("/cache/models--Systran--faster-whisper-large-v3")
        with patch("hebrewscribe.ui.app.cached_model_dir", return_value=cached):
            assert host._confirm_first_download(self.LARGE_V3) is True
        assert host.asked == []

    def test_a_folder_the_user_keeps_is_never_announced(self, tmp_path):
        folder = tmp_path / "whisper-large-v3-turbo-ct2"
        folder.mkdir()
        host = _DownloadHost("ivrit-ai turbo v3 [local]", str(folder))
        with patch("hebrewscribe.ui.app.cached_model_dir", return_value=None):
            assert host._confirm_first_download(str(folder)) is True
        assert host.asked == []

    def test_a_batch_run_still_answers_from_the_label(self):
        host = _DownloadHost(self.OPENAI_LABEL, "large")
        assert host._confirm_first_download() is True
        assert host.asked == []


class TestRemoveSuperseded:
    def _entry(self):
        return [{"spec": OLD_SPEC, "name": "ivrit-ai large-v3",
                 "bytes": 3_087_280_000}]

    def test_reports_the_measured_space_freed(self):
        host = _DownloadHost(TURBO_HUB_LABEL, TURBO, source="hub")
        with patch("hebrewscribe.ui.app.delete_cached_model",
                   return_value=3_087_280_000):
            host._remove_superseded(self._entry())
        assert any("3.1 GB" in msg for _lvl, msg in host.logged)
        assert not [lvl for lvl, _m in host.logged if lvl == "warning"]

    def test_confirms_a_removal_whose_size_is_unknown(self):
        """Say the model went, without naming a figure that was not measured."""
        host = _DownloadHost(TURBO_HUB_LABEL, TURBO, source="hub")
        with patch("hebrewscribe.ui.app.delete_cached_model", return_value=0):
            host._remove_superseded(self._entry())
        messages = [msg for _lvl, msg in host.logged]
        assert len(messages) == 1
        assert "Removed 1 model" in messages[0]
        assert "freeing" not in messages[0]
        assert not [lvl for lvl, _m in host.logged if lvl == "warning"]

    def test_claims_nothing_when_the_removal_fails(self):
        """A locked file is ordinary — say so, never report space not freed."""
        host = _DownloadHost(TURBO_HUB_LABEL, TURBO, source="hub")
        with patch("hebrewscribe.ui.app.delete_cached_model", return_value=None):
            host._remove_superseded(self._entry())
        assert not [msg for _l, msg in host.logged if "freeing" in msg]
        warnings = [msg for lvl, msg in host.logged if lvl == "warning"]
        assert len(warnings) == 1
        assert "ivrit-ai large-v3" in warnings[0]

    def test_reports_a_partial_removal_honestly(self):
        host = _DownloadHost(TURBO_HUB_LABEL, TURBO, source="hub")
        entries = self._entry() + [{"spec": "ivrit-ai/whisper-large-v2-ct2",
                                    "name": "ivrit-ai large-v2",
                                    "bytes": 3_087_280_000}]
        with patch("hebrewscribe.ui.app.delete_cached_model",
                   side_effect=[3_087_280_000, None]):
            host._remove_superseded(entries)
        freed = [msg for _l, msg in host.logged if "freeing" in msg]
        assert len(freed) == 1
        assert "1 model" in freed[0]
        assert [lvl for lvl, _m in host.logged].count("warning") == 1


# ---------------------------------------------------------------------------
# Re-picking a model whose label stopped existing
# ---------------------------------------------------------------------------

class _RefreshHost:
    """The subset of TranscriberApp that refresh_models reads."""

    def __init__(self, language="he", backend="faster-whisper", selected=""):
        self.language_var = _FakeVar(language)
        self.backend_var = _FakeVar(backend)
        self.model_var = _FakeVar(selected)
        self.model_labels = []
        self.model_map = {}
        self.config_data = {}


for _name in ("refresh_models", "_on_language_changed"):
    setattr(_RefreshHost, _name, getattr(TranscriberApp, _name))


# What the cache holds after a user takes the prompt's default "Download"
# button: the new model arrives and the retired one stays. Detection reports
# identities; the labels are what refresh_models composes for them.
_TURBO_LOCAL = ("whisper-large-v3-turbo-ct2", "/c/turbo")
_TURBO_LOCAL_LABEL = "★ ivrit-ai turbo v3 [local] — Hebrew · 1.6 GB"
_OLD_LOCAL = ("whisper-large-v3-ct2", "/c/old")
_OLD_LOCAL_LABEL = "ivrit-ai large-v3 [local] — Hebrew · 3.1 GB"


class TestRefreshModelsReselection:
    def _refresh(self, host, local):
        with patch("hebrewscribe.core.models.detect_faster_whisper_local_models",
                   return_value=list(local)):
            host.refresh_models()
        return host.model_var.get()

    def test_the_retired_model_sorts_first_among_the_hebrew_labels(self):
        """The premise: alphabetical order prefers the model this version retired.

        The recommended label carries a leading star, which sorts after a plain
        letter, so the first entry is the one that must not be chosen.
        """
        host = _RefreshHost()
        self._refresh(host, [_OLD_LOCAL, _TURBO_LOCAL])
        assert host.model_labels[0] == _OLD_LOCAL_LABEL

    def test_a_finished_download_keeps_the_recommended_model(self):
        """The selection held a "[hub]" label; the download makes it "[local]".

        The old label is gone from the list, so a model has to be re-picked, and
        it must be the recommendation rather than whatever sorts first.
        """
        from hebrewscribe.core.models import KNOWN_MODELS, RECOMMENDED_MODEL
        host = _RefreshHost(selected=TURBO_HUB_LABEL)
        picked = self._refresh(host, [_OLD_LOCAL, _TURBO_LOCAL])
        assert picked == _TURBO_LOCAL_LABEL
        assert KNOWN_MODELS[RECOMMENDED_MODEL["he"]]["friendly"] in picked

    def test_a_still_valid_selection_is_left_alone(self):
        host = _RefreshHost(selected=_OLD_LOCAL_LABEL)
        picked = self._refresh(host, [_OLD_LOCAL, _TURBO_LOCAL])
        assert picked == _OLD_LOCAL_LABEL

    def test_the_recommendation_wins_even_when_it_must_be_downloaded(self):
        """Only the retired model is cached, so the recommendation is a hub entry.

        Re-picking still names it, which is what leads the user to the model
        this version actually uses instead of the one it retired.
        """
        host = _RefreshHost(selected="something that no longer exists")
        picked = self._refresh(host, [_OLD_LOCAL])
        assert picked == TURBO_HUB_LABEL

    def test_a_language_with_no_recommendation_falls_back_to_the_first(self):
        host = _RefreshHost(language="fr", selected="gone")
        picked = self._refresh(host, [_OLD_LOCAL, _TURBO_LOCAL])
        assert picked == host.model_labels[0]


# A cached copy of a curated multilingual model, as detection reports it.
_WL3_LOCAL = ("faster-whisper-large-v3", "/c/wl3")
_WL3_SPEC = "Systran/faster-whisper-large-v3"


class TestSavedSpecSelection:
    """The saved pick is a model spec; the ladder must find it whether the
    list offers that model as a hub id or as a cached copy's path."""

    def _pick(self, host, local):
        with patch("hebrewscribe.core.models.detect_faster_whisper_local_models",
                   return_value=list(local)):
            host._on_language_changed()
        return host.model_var.get()

    def test_a_saved_repository_id_matches_the_hub_entry(self):
        host = _RefreshHost()
        host.config_data["last_model_he"] = _WL3_SPEC
        picked = self._pick(host, [])
        assert host.model_map[picked] == _WL3_SPEC

    def test_a_saved_repository_id_matches_its_cached_copy(self):
        """Once the model is cached, the list offers it under its path and
        drops the hub entry — the saved id must still select it rather
        than fall through to the recommendation."""
        host = _RefreshHost()
        host.config_data["last_model_he"] = _WL3_SPEC
        picked = self._pick(host, [_WL3_LOCAL])
        assert host.model_map[picked] == _WL3_LOCAL[1]

    def test_a_migrated_pick_survives_the_upgrade(self):
        """End to end from a stored pre-2.4 label: the migration turns it
        into a spec, and the ladder resolves that spec to the cached copy
        the label named."""
        from hebrewscribe.core.settings import migrate_model_policy
        config = {"model_policy_version": 1,
                  "last_model_he":
                      "★ whisper large-v3 [local] — Multilingual · 3.1 GB"}
        with patch(
                "hebrewscribe.core.models.detect_faster_whisper_local_models",
                return_value=[]):
            assert migrate_model_policy(config) is True
        assert config["last_model_he"] == _WL3_SPEC
        host = _RefreshHost()
        host.config_data.update(config)
        picked = self._pick(host, [_WL3_LOCAL])
        assert host.model_map[picked] == _WL3_LOCAL[1]


# ---------------------------------------------------------------------------
# file_started is where the claim is handed back
# ---------------------------------------------------------------------------


class _FileStartedHost:
    """The state _handle_event's file_started branch reaches for.

    set_tree_row and _release_claim are the real methods, so what these tests
    observe is the order the handler puts them in.
    """

    def __init__(self, paths=("a.mp3", "b.mp3")):
        install_file_queue(self, paths)
        from tests.helpers import install_session
        install_session(self)
        self.file_items = {}
        self.file_tree = MockTreeview()
        for idx, path in enumerate(paths):
            item_id = self.file_tree.insert(
                "", "end", text=Path(path).name,
                values=("", "Queued", ""), tags=("queued",))
            self.file_items[path] = item_id
            self.file_status[path] = "queued"
        self.file_durations = {}
        self.file_outputs = {}
        self.file_previews = {}
        self.file_speakers = {}
        self._file_wall_starts = {}
        self._file_paused_starts = {}
        self._run_started_paths = set()
        self._paused_total = 0.0
        self._pause_started_at = None
        self._current_file_path = None
        self._log_current_file = None
        self._log_current_phase = ""
        self._batch_audio_done_current = 0.0
        self._current_file_pct = 0.0
        self._current_file_idx = 0
        self._current_file_total = 0
        self._last_file_speed = None
        self._last_file_eta = None
        self._last_file_elapsed_s = 0.0
        self._segments_done = 0
        self._words_transcribed = 0
        self.current_file_var = _FakeVar()
        self._run_pct_var = _FakeVar()
        self.current_phase_var = _FakeVar()
        self.current_progress = _FakeProgress()
        # What the status map read each time a claim was handed back.
        self.status_when_released = []

    def _release_claim(self, path_str):
        self.status_when_released.append(self.file_status.get(path_str))
        TranscriberApp._release_claim(self, path_str)

    # Scenery: the rest of the branch paints the run card and the log.
    def _ensure_determinate_progress(self): pass

    def _activity_on_file_started(self, path_str, name): pass

    def _cancel_progress_anim(self, bar): pass

    def _reset_preview(self): pass

    def _apply_app_state(self, state, **kwargs): pass

    def _redraw_tree_progress(self): pass


_FileStartedHost._handle_event = TranscriberApp._handle_event
_FileStartedHost.set_tree_row = TranscriberApp.set_tree_row
_FileStartedHost._row_tags = TranscriberApp._row_tags
_FileStartedHost._row_cells = TranscriberApp._row_cells
_FileStartedHost._shown_status = TranscriberApp._shown_status
_FileStartedHost._is_queued = TranscriberApp._is_queued
_FileStartedHost._row_image = TranscriberApp._row_image
install_row_images(_FileStartedHost)
_FileStartedHost._transcript_cell = TranscriberApp._transcript_cell
_FileStartedHost._status_tag = staticmethod(TranscriberApp._status_tag)
_FileStartedHost._paused_now = TranscriberApp._paused_now
_FileStartedHost.run_total = TranscriberApp.run_total
_FileStartedHost._show_transcript_header = lambda self, path=None: None
_FileStartedHost._refresh_run_subtitle = lambda self: None
_FileStartedHost._note_phase = lambda self, phase: None
_FileStartedHost._update_stop_button_visibility = lambda self: None


def _drain_file_started(host, path="a.mp3"):
    """What the GUI does with the event the worker posts for *path*."""
    host._handle_event("file_started", {"path": path, "name": path,
                                        "phase": "preparing",
                                        "duration": 12.0})


class TestFileStartedHandsTheClaimBack:
    """A claim covers one file from the moment the worker takes it until its
    row carries the answer instead. file_started is the handler that makes
    that swap, and it has to finish the row before it lets the claim go."""

    def test_the_handler_gives_the_claim_back(self):
        host = _FileStartedHost()
        assert host._queue.next_file() == "a.mp3"
        _drain_file_started(host)
        assert host._claimed_paths == set(), "the claim outlived its purpose"
        assert host._queue.next_file() == "b.mp3"

    def test_the_claim_is_held_until_the_row_says_running(self):
        host = _FileStartedHost()
        host._queue.next_file()
        _drain_file_started(host)
        assert host.status_when_released == ["running"], (
            "the claim was let go while the row still read Queued, leaving "
            "the file free to be handed out twice")


class TestARetryStartsTheFilesTranscriptAgain:
    """A file cancelled or failed part way through keeps the text it
    produced, so its row can still be opened. The next attempt on that file
    writes the transcript from the start, and the row must open that
    attempt alone — not one attempt after the other."""

    def test_the_previous_attempts_text_goes(self):
        host = _FileStartedHost()
        host.file_previews["a.mp3"] = [("half a sentence\n", "ltr")]
        host._queue.next_file()
        _drain_file_started(host)
        assert "a.mp3" not in host.file_previews

    def test_the_previous_attempts_speakers_go_with_it(self):
        host = _FileStartedHost()
        host.file_speakers["a.mp3"] = {"Speaker 1", "Speaker 2"}
        host._queue.next_file()
        _drain_file_started(host)
        assert "a.mp3" not in host.file_speakers

    def test_every_other_file_keeps_its_transcript(self):
        host = _FileStartedHost()
        host.file_previews["a.mp3"] = [("half a sentence\n", "ltr")]
        host.file_previews["b.mp3"] = [("a finished file\n", "ltr")]
        host.file_speakers["b.mp3"] = {"Speaker 1"}
        host._queue.next_file()
        _drain_file_started(host)
        assert host.file_previews["b.mp3"] == [("a finished file\n", "ltr")]
        assert host.file_speakers["b.mp3"] == {"Speaker 1"}
