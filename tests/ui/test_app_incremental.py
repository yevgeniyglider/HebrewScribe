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
        self.file_paths = list(paths)
        self._queue_lock = threading.Lock()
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
        self._batch_audio_total = 0.0

        if statuses is None:
            statuses = {p: "Queued" for p in paths}
        self._statuses = statuses
        self._build_tree()

    def _build_tree(self):
        self.file_tree._items.clear()
        self.file_tree._children.clear()
        self.file_tree._counter = 0
        self.file_items.clear()
        for idx, path in enumerate(self.file_paths):
            status = self._statuses.get(path, "Queued")
            ordinal = idx + 1
            item_id = self.file_tree.insert(
                "", "end",
                values=(ordinal, status, "", "", path.split("/")[-1], path),
                tags=(status.lower(),)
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
        assert counts == {"Queued": 3, "Done": 0, "Failed": 0, "Running": 0, "Cancelled": 0}

    def test_mixed_statuses(self):
        h = IncrementalHarness(
            ["a.wav", "b.wav", "c.wav", "d.wav"],
            {"a.wav": "Done", "b.wav": "Done", "c.wav": "Failed", "d.wav": "Queued"}
        )
        counts = _count_by_status(h)
        assert counts == {"Queued": 1, "Done": 2, "Failed": 1, "Running": 0, "Cancelled": 0}

    def test_all_done(self):
        h = IncrementalHarness(
            ["a.wav", "b.wav"],
            {"a.wav": "Done", "b.wav": "Done"}
        )
        counts = _count_by_status(h)
        assert counts == {"Queued": 0, "Done": 2, "Failed": 0, "Running": 0, "Cancelled": 0}

    def test_empty_queue(self):
        h = IncrementalHarness([])
        counts = _count_by_status(h)
        assert counts == {"Queued": 0, "Done": 0, "Failed": 0, "Running": 0, "Cancelled": 0}

    def test_with_running(self):
        h = IncrementalHarness(
            ["a.wav", "b.wav"],
            {"a.wav": "Running", "b.wav": "Queued"}
        )
        counts = _count_by_status(h)
        assert counts == {"Queued": 1, "Done": 0, "Failed": 0, "Running": 1, "Cancelled": 0}

    def test_with_cancelled(self):
        h = IncrementalHarness(
            ["a.wav", "b.wav", "c.wav"],
            {"a.wav": "Done", "b.wav": "Cancelled", "c.wav": "Queued"}
        )
        counts = _count_by_status(h)
        assert counts == {"Queued": 1, "Done": 1, "Failed": 0, "Running": 0, "Cancelled": 1}


# ---------------------------------------------------------------------------
# Tests: _update_contextual_banner
# ---------------------------------------------------------------------------

class TestUpdateContextualBanner:
    def test_queued_only_shows_ready_to_start(self):
        h = IncrementalHarness(["a.wav", "b.wav"])
        _update_contextual_banner(h)
        assert h._last_banner_state == "idle"
        assert "ready to start" in h._last_banner_text
        assert "Start transcription" in h.start_button.text

    def test_done_plus_queued_shows_continue(self):
        h = IncrementalHarness(
            ["a.wav", "b.wav", "c.wav"],
            {"a.wav": "Done", "b.wav": "Queued", "c.wav": "Queued"}
        )
        _update_contextual_banner(h)
        assert h._last_banner_state == "ready"
        assert "ready to continue" in h._last_banner_text
        assert "1 done" in h._last_banner_text
        assert "2 queued" in h._last_banner_text
        assert "Continue" in h.start_button.text
        assert "2" in h.start_button.text

    def test_cancelled_counts_toward_continue(self):
        h = IncrementalHarness(
            ["a.wav", "b.wav", "c.wav"],
            {"a.wav": "Done", "b.wav": "Cancelled", "c.wav": "Queued"}
        )
        _update_contextual_banner(h)
        assert h._last_banner_state == "ready"
        assert "1 cancelled" in h._last_banner_text
        assert "Continue" in h.start_button.text
        assert "2" in h.start_button.text

    def test_all_done_no_change(self):
        h = IncrementalHarness(
            ["a.wav", "b.wav"],
            {"a.wav": "Done", "b.wav": "Done"}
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
            {"a.wav": "Failed", "b.wav": "Queued", "c.wav": "Queued"}
        )
        _update_contextual_banner(h)
        assert h._last_banner_state == "ready"
        assert "1 failed" in h._last_banner_text
        assert "2 queued" in h._last_banner_text

    def test_empty_queue_goes_idle(self):
        h = IncrementalHarness([])
        _update_contextual_banner(h)
        assert h._last_banner_state == "idle"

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
            {"a.wav": "Done", "b.wav": "Done", "c.wav": "Done",
             "d.wav": "Queued", "e.wav": "Queued"}
        )
        counts = _count_by_status(h)
        assert counts["Queued"] == 2
        assert counts["Done"] == 3

    def test_no_queued_files_detected(self):
        """When all files are Done, queued count should be 0."""
        h = IncrementalHarness(
            ["a.wav", "b.wav"],
            {"a.wav": "Done", "b.wav": "Done"}
        )
        counts = _count_by_status(h)
        assert counts["Queued"] == 0

    def test_failed_not_counted_as_queued(self):
        h = IncrementalHarness(
            ["a.wav", "b.wav"],
            {"a.wav": "Failed", "b.wav": "Done"}
        )
        counts = _count_by_status(h)
        assert counts["Queued"] == 0
        assert counts["Failed"] == 1


# ---------------------------------------------------------------------------
# next_file must never touch the Treeview (worker thread — no Tk calls)
# ---------------------------------------------------------------------------

class _ExplodingTree:
    def __getattr__(self, name):
        raise AssertionError(f"next_file touched the Treeview (.{name})")


class _NextFileHost:
    def __init__(self):
        self.file_paths = ["a.mp3", "b.mp3", "c.mp3"]
        self.file_status = {"a.mp3": "Done", "b.mp3": "Queued", "c.mp3": "Queued"}
        self._queue_lock = threading.Lock()
        self._claimed_paths = set()
        self.file_tree = _ExplodingTree()


def test_next_file_reads_status_map_not_tree():
    from hebrewscribe.ui.app import TranscriberApp
    host = _NextFileHost()
    assert TranscriberApp.next_file(host) == "b.mp3"

    host.file_status["b.mp3"] = "Running"
    assert TranscriberApp.next_file(host) == "c.mp3"

    host.file_status["c.mp3"] = "Failed"
    assert TranscriberApp.next_file(host) is None


def test_next_file_treats_unknown_path_as_queued():
    from hebrewscribe.ui.app import TranscriberApp
    host = _NextFileHost()
    host.file_paths.append("new.mp3")  # appended before refresh ran
    host.file_status.update({"b.mp3": "Done", "c.mp3": "Done"})
    assert TranscriberApp.next_file(host) == "new.mp3"


# ---------------------------------------------------------------------------
# _append_files must refuse additions while a run is active
# ---------------------------------------------------------------------------

class _AliveThread:
    @staticmethod
    def is_alive():
        return True


class _AppendHost:
    def __init__(self):
        self.worker_thread = _AliveThread()
        self.file_paths = []
        self.logged = []
        self._run_locked = False
        self._no_files_notice_pending = False
        self.notices = []

    def log(self, msg):
        self.logged.append(msg)

    def bell(self):
        pass

    def _notify_no_files(self, message, title="No files added"):
        self.notices.append((title, message))

    _RUN_BUSY_TITLE = TranscriberApp._RUN_BUSY_TITLE
    _run_busy_message = TranscriberApp._run_busy_message
    _notify_run_busy = TranscriberApp._notify_run_busy
    _run_active = None  # bound below


def test_append_files_blocked_mid_run():
    from hebrewscribe.ui.app import TranscriberApp
    _AppendHost._run_active = TranscriberApp._run_active
    host = _AppendHost()
    TranscriberApp._append_files(host, ["x.mp3"])
    assert host.file_paths == []
    assert any("running" in m.lower() for m in host.logged)
    # The activity log is not the visible tab during a run, so the refusal
    # must also surface as a notice the user can actually see.
    assert host.notices and "running" in host.notices[0][1].lower()
    # ...and it is titled as an app-state refusal, not a filter outcome.
    assert host.notices[0][0] == "Transcription in progress"


# ---------------------------------------------------------------------------
# Model policy: the config cache of "which model for this language" must be
# dropped when the chosen model changes, or an existing install never moves.
# ---------------------------------------------------------------------------

class TestMigrateModelPolicy:
    def _migrate(self, config):
        from hebrewscribe.ui.app import _migrate_model_policy
        return _migrate_model_policy(config)

    def test_clears_a_cached_pick_and_stamps_the_version(self):
        from hebrewscribe.core.models import MODEL_POLICY_VERSION
        config = {"last_model_he": "★ ivrit-ai large-v3 [local] — Hebrew · 3.1 GB"}
        assert self._migrate(config) is True
        assert "last_model_he" not in config
        assert config["model_policy_version"] == MODEL_POLICY_VERSION

    def test_clears_every_language_not_just_hebrew(self):
        config = {
            "last_model_he": "★ ivrit-ai large-v3 [local] — Hebrew · 3.1 GB",
            "last_model_en": "distil-large-v3 [hub] — English · 1.5 GB",
            "last_model_ru": "whisper large-v3 [hub] — Multilingual · 3.1 GB",
        }
        self._migrate(config)
        assert not [k for k in config if k.startswith("last_model_")]

    def test_keeps_a_pick_the_policy_says_nothing_about(self):
        """openai-whisper model names are outside this policy.

        Its labels name none of the models the policy governs, and no
        recommendation resolves to one, so clearing the pick would silently
        downgrade the run to whichever model happens to sort first.
        """
        config = {"last_model_he": "large [local] — Multilingual · 3.1 GB"}
        assert self._migrate(config) is True
        assert config["last_model_he"] == "large [local] — Multilingual · 3.1 GB"

    def test_is_idempotent(self):
        config = {"last_model_he": "★ ivrit-ai large-v3 [local] — Hebrew · 3.1 GB"}
        assert self._migrate(config) is True
        before = dict(config)
        assert self._migrate(config) is False
        assert config == before

    def test_stamps_a_config_that_has_no_cached_pick(self):
        """A fresh install must not be migrated again on its second launch."""
        config = {"last_language": "he"}
        assert self._migrate(config) is True
        assert self._migrate(config) is False

    def test_touches_nothing_else(self):
        config = {
            "last_model_he": "★ ivrit-ai large-v3 [local] — Hebrew · 3.1 GB",
            "last_language": "he",
            "last_output_dir": "/tmp/out",
            "last_beam_size": 5,
            "download_confirmed_models": ["ivrit-ai/whisper-large-v3-ct2"],
        }
        self._migrate(config)
        assert config["last_language"] == "he"
        assert config["last_output_dir"] == "/tmp/out"
        assert config["last_beam_size"] == 5
        assert config["download_confirmed_models"] == [
            "ivrit-ai/whisper-large-v3-ct2"]

    def test_a_migrated_config_resolves_hebrew_to_the_current_model(self):
        """End to end: the stale label is gone, so the recommendation wins."""
        from hebrewscribe.core.models import (FASTER_WHISPER_MODELS, KNOWN_MODELS,
                                         RECOMMENDED_MODEL, friendly_label)
        config = {"last_model_he": "★ ivrit-ai large-v3 [local] — Hebrew · 3.1 GB"}
        self._migrate(config)
        assert config.get("last_model_he", "") == ""
        # What _on_language_changed falls through to: the recommendation, which
        # must name a model the app actually offers.
        labels = [friendly_label(repo, "hub") for repo in FASTER_WHISPER_MODELS]
        picked = [lbl for lbl in labels if RECOMMENDED_MODEL["he"] in lbl]
        assert len(picked) == 1
        assert KNOWN_MODELS["ivrit-ai/whisper-large-v3-turbo-ct2"][
            "friendly"] in picked[0]


# ---------------------------------------------------------------------------
# First-use download prompt: reclaiming the space a superseded model holds
# ---------------------------------------------------------------------------

class _DownloadHost:
    """The subset of TranscriberApp the download prompt reads."""

    def __init__(self, label, spec, confirmed=None):
        self.model_var = _FakeVar(label)
        self.model_map = {label: spec}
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
                 "_remove_superseded", "_parse_model_label"):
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
        host = _DownloadHost(TURBO_HUB_LABEL, TURBO)
        with patch("hebrewscribe.ui.app.cached_model_dir", return_value=None):
            assert host._confirm_first_download() is True
            assert host._confirm_first_download() is True
        assert len(host.asked) == 1
        assert host.config_data["download_confirmed_models"] == [TURBO]

    def test_declining_leaves_the_model_unconfirmed(self):
        host = _DownloadHost(TURBO_HUB_LABEL, TURBO)
        host.answer = False
        with patch("hebrewscribe.ui.app.cached_model_dir", return_value=None):
            assert host._confirm_first_download() is False
        assert host.config_data["download_confirmed_models"] == []

    def test_passes_the_name_and_size_through(self):
        host = _DownloadHost(TURBO_HUB_LABEL, TURBO)
        with patch("hebrewscribe.ui.app.cached_model_dir", return_value=None):
            host._confirm_first_download()
        friendly, size_str, superseded = host.asked[0]
        assert friendly == "ivrit-ai turbo v3"
        assert size_str == "1.6 GB"
        assert superseded == []

    def test_offers_a_superseded_model_for_removal(self):
        host = _DownloadHost(TURBO_HUB_LABEL, TURBO)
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
        host = _DownloadHost(TURBO_HUB_LABEL, TURBO)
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
        host = _DownloadHost(TURBO_HUB_LABEL, TURBO)
        with patch("hebrewscribe.ui.app.delete_cached_model",
                   return_value=3_087_280_000):
            host._remove_superseded(self._entry())
        assert any("3.1 GB" in msg for _lvl, msg in host.logged)
        assert not [lvl for lvl, _m in host.logged if lvl == "warning"]

    def test_confirms_a_removal_whose_size_is_unknown(self):
        """Say the model went, without naming a figure that was not measured."""
        host = _DownloadHost(TURBO_HUB_LABEL, TURBO)
        with patch("hebrewscribe.ui.app.delete_cached_model", return_value=0):
            host._remove_superseded(self._entry())
        messages = [msg for _lvl, msg in host.logged]
        assert len(messages) == 1
        assert "Removed 1 model" in messages[0]
        assert "freeing" not in messages[0]
        assert not [lvl for lvl, _m in host.logged if lvl == "warning"]

    def test_claims_nothing_when_the_removal_fails(self):
        """A locked file is ordinary — say so, never report space not freed."""
        host = _DownloadHost(TURBO_HUB_LABEL, TURBO)
        with patch("hebrewscribe.ui.app.delete_cached_model", return_value=None):
            host._remove_superseded(self._entry())
        assert not [msg for _l, msg in host.logged if "freeing" in msg]
        warnings = [msg for lvl, msg in host.logged if lvl == "warning"]
        assert len(warnings) == 1
        assert "ivrit-ai large-v3" in warnings[0]

    def test_reports_a_partial_removal_honestly(self):
        host = _DownloadHost(TURBO_HUB_LABEL, TURBO)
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

class _FakeCombo:
    def __init__(self):
        self.values = {}

    def __setitem__(self, key, value):
        self.values[key] = value

    def __getitem__(self, key):
        return self.values[key]


class _RefreshHost:
    """The subset of TranscriberApp that refresh_models reads."""

    def __init__(self, language="he", backend="faster-whisper", selected=""):
        self.language_var = _FakeVar(language)
        self.backend_var = _FakeVar(backend)
        self.model_var = _FakeVar(selected)
        self.model_combo = _FakeCombo()
        self.model_map = {}
        self.config_data = {}


for _name in ("refresh_models", "_parse_model_label"):
    setattr(_RefreshHost, _name, getattr(TranscriberApp, _name))


# What the cache holds after a user takes the prompt's default "Download"
# button: the new model arrives and the retired one stays.
_TURBO_LOCAL = ("★ ivrit-ai turbo v3 [local] — Hebrew · 1.6 GB", "/c/turbo")
_OLD_LOCAL = ("ivrit-ai large-v3 [local] — Hebrew · 3.1 GB", "/c/old")


class TestRefreshModelsReselection:
    def _refresh(self, host, local):
        with patch("hebrewscribe.ui.app.detect_faster_whisper_local_models",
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
        assert host.model_combo["values"][0] == _OLD_LOCAL[0]

    def test_a_finished_download_keeps_the_recommended_model(self):
        """The selection held a "[hub]" label; the download makes it "[local]".

        The old label is gone from the list, so a model has to be re-picked, and
        it must be the recommendation rather than whatever sorts first.
        """
        from hebrewscribe.core.models import RECOMMENDED_MODEL
        host = _RefreshHost(selected=TURBO_HUB_LABEL)
        picked = self._refresh(host, [_OLD_LOCAL, _TURBO_LOCAL])
        assert picked == _TURBO_LOCAL[0]
        assert RECOMMENDED_MODEL["he"] in picked

    def test_a_still_valid_selection_is_left_alone(self):
        host = _RefreshHost(selected=_OLD_LOCAL[0])
        picked = self._refresh(host, [_OLD_LOCAL, _TURBO_LOCAL])
        assert picked == _OLD_LOCAL[0]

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
        assert picked == host.model_combo["values"][0]


# ---------------------------------------------------------------------------
# next_file claims what it hands out
# ---------------------------------------------------------------------------

class TestNextFileClaimsWhatItHandsOut:
    """The row does not read "Running" until the GUI has drained
    file_started, and the poll runs every 120 ms. A file that fails faster
    than that was still "Queued" when the worker came back for the next one,
    so the same file was handed out and failed again, several times over."""

    def test_a_file_is_not_handed_out_twice_before_the_row_catches_up(self):
        from hebrewscribe.ui.app import TranscriberApp
        host = _NextFileHost()
        # No GUI drain between the two calls: file_status stays untouched.
        first = TranscriberApp.next_file(host)
        second = TranscriberApp.next_file(host)
        assert first == "b.mp3"
        assert second == "c.mp3", "the same file was handed out twice"

    def test_the_queue_runs_out_rather_than_repeating(self):
        from hebrewscribe.ui.app import TranscriberApp
        host = _NextFileHost()
        handed = [TranscriberApp.next_file(host) for _ in range(4)]
        assert handed == ["b.mp3", "c.mp3", None, None]

    def test_releasing_a_claim_puts_a_still_queued_file_back(self):
        from hebrewscribe.ui.app import TranscriberApp
        host = _NextFileHost()
        assert TranscriberApp.next_file(host) == "b.mp3"
        TranscriberApp._release_claim(host, "b.mp3")
        # The status map is the authority: a claim dropped while the row
        # still reads Queued leaves the file free to be handed out again.
        assert TranscriberApp.next_file(host) == "b.mp3"

    def test_a_released_claim_defers_to_the_status_map(self):
        from hebrewscribe.ui.app import TranscriberApp
        host = _NextFileHost()
        assert TranscriberApp.next_file(host) == "b.mp3"
        host.file_status["b.mp3"] = "Running"
        TranscriberApp._release_claim(host, "b.mp3")
        assert TranscriberApp.next_file(host) == "c.mp3"

    def test_releasing_nothing_is_harmless(self):
        from hebrewscribe.ui.app import TranscriberApp
        host = _NextFileHost()
        TranscriberApp._release_claim(host, None)
        TranscriberApp._release_claim(host, "never-claimed.mp3")
        assert TranscriberApp.next_file(host) == "b.mp3"


# ---------------------------------------------------------------------------
# file_started is where the claim is handed back
# ---------------------------------------------------------------------------


class _FileStartedHost:
    """The state _handle_event's file_started branch reaches for.

    set_tree_row and _release_claim are the real methods, so what these tests
    observe is the order the handler puts them in.
    """

    def __init__(self, paths=("a.mp3", "b.mp3")):
        self.file_paths = list(paths)
        self._queue_lock = threading.Lock()
        self._claimed_paths = set()
        self.file_status = {}
        self.file_items = {}
        self.file_tree = MockTreeview()
        for idx, path in enumerate(paths):
            item_id = self.file_tree.insert(
                "", "end",
                values=(idx + 1, "Queued", "", "", Path(path).name, path),
                tags=("queued",))
            self.file_items[path] = item_id
            self.file_status[path] = "Queued"
        self._tree_progress = {}
        self._file_wall_starts = {}
        self._file_paused_starts = {}
        self._run_started_paths = set()
        self._paused_total = 0.0
        self._pause_started_at = None
        self._current_file_path = None
        self._log_current_file = None
        self._log_current_phase = ""
        self._batch_audio_total = 0.0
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

    def _refresh_breathing_lines(self): pass

    def _redraw_tree_progress(self): pass


_FileStartedHost._handle_event = TranscriberApp._handle_event
_FileStartedHost.set_tree_row = TranscriberApp.set_tree_row
_FileStartedHost._status_tag = staticmethod(TranscriberApp._status_tag)
_FileStartedHost.next_file = TranscriberApp.next_file
_FileStartedHost._paused_now = TranscriberApp._paused_now


def _drain_file_started(host, path="a.mp3"):
    """What the GUI does with the event the worker posts for *path*."""
    host._handle_event("file_started", {"path": path, "name": path,
                                        "idx": 1, "total": 2, "duration": 12.0})


class TestFileStartedHandsTheClaimBack:
    """A claim covers one file from the moment the worker takes it until its
    row carries the answer instead. file_started is the handler that makes
    that swap, and it has to finish the row before it lets the claim go."""

    def test_the_handler_gives_the_claim_back(self):
        host = _FileStartedHost()
        assert TranscriberApp.next_file(host) == "a.mp3"
        _drain_file_started(host)
        assert host._claimed_paths == set(), "the claim outlived its purpose"
        assert TranscriberApp.next_file(host) == "b.mp3"

    def test_the_claim_is_held_until_the_row_says_running(self):
        host = _FileStartedHost()
        TranscriberApp.next_file(host)
        _drain_file_started(host)
        assert host.status_when_released == ["Running"], (
            "the claim was let go while the row still read Queued, leaving "
            "the file free to be handed out twice")
