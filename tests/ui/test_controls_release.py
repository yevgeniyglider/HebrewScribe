"""The run-end release path: Start must come back when the run is over.

The done/failed/fatal_error drain can run while the worker thread is still
tearing down (model unload can outlast the 120 ms poll), so the release must
answer to the run flag the handler just cleared, not to the thread. Headless:
the harness carries only the attributes each unbound TranscriberApp method
reads (established pattern of test_app_incremental.py).
"""

import hebrewscribe.ui.app as app_mod
from hebrewscribe.ui.app import TranscriberApp


class _FakeVar:
    def __init__(self, value=""):
        self._value = value

    def get(self):
        return self._value

    def set(self, value):
        self._value = value


class _FakeLabel:
    def configure(self, **kw):
        pass


class _AliveThread:
    def is_alive(self):
        return True


class _ReleaseHarness:
    """Drives the real set_controls_running(False) over stubbed widgets."""

    def _set_sash_colour(self, colour):
        self.sash_colour = colour

    def __init__(self):
        # Run state as the done drain sees it: flag still up, thread alive.
        self._run_locked = True
        self.worker_thread = _AliveThread()
        self._recording_locked = False
        self._recorder = None
        # Readiness inputs, all satisfied.
        self.file_paths = ["/a/x.wav"]
        self.model_var = _FakeVar("Tiny")
        self.model_map = {"Tiny": "Systran/faster-whisper-tiny"}
        self.output_dir_var = _FakeVar("/tmp/out")
        self.format_vars = {"txt": _FakeVar(True)}
        self.beam_size_var = _FakeVar("5")
        self.batch_size_var = _FakeVar("0")
        self.diarize_var = _FakeVar(False)
        self.num_speakers_var = _FakeVar("0")
        self.readiness_var = _FakeVar("")
        self.readiness_label = _FakeLabel()
        # Widgets the release path touches.
        self.start_button = object()
        self._btn_add_files = object()
        self._empty_add_btn = None
        self._all_settings_link = None
        self.record_button = None
        self.dialog_locked = []
        self.file_errors = {}
        self._sleep_inhibitor = self
        self.enabled = {}  # id(btn) -> last enabled value
        self.sash_colour = None
        self._run_paused = True

    # -- recorded seam ----------------------------------------------------
    def _set_button_enabled(self, btn, enabled):
        self.enabled[id(btn)] = enabled

    def start_enabled(self):
        return self.enabled.get(id(self.start_button))

    # -- inert collaborators ----------------------------------------------
    def release(self):  # the sleep inhibitor
        pass

    def _hide_run_controls(self):
        pass

    def _stop_liveness_ticker(self):
        pass

    def _stop_pause_blink(self):
        pass

    def _set_dialog_locked(self, locked):
        self.dialog_locked.append(locked)

    def _update_queue_button_state(self):
        pass

    def _update_move_button_state(self):
        pass

    def _update_add_button_state(self):
        pass

    def _update_contextual_banner(self, worker_finished=False):
        pass


_ReleaseHarness.set_controls_running = TranscriberApp.set_controls_running
_ReleaseHarness._set_run_locked = TranscriberApp._set_run_locked
_ReleaseHarness._check_readiness = TranscriberApp._check_readiness
# The check states the same answer on the plan card; the harness has no
# card, and the method returns on the widget it cannot find.
_ReleaseHarness._refresh_plan_card = TranscriberApp._refresh_plan_card
_ReleaseHarness._run_active = TranscriberApp._run_active
_ReleaseHarness._recording_active = TranscriberApp._recording_active


class TestRunEndRelease:
    def test_start_released_while_worker_tears_down(self):
        """The drain must re-enable Start even though the thread is alive."""
        h = _ReleaseHarness()
        h.set_controls_running(False)
        assert h._run_locked is False
        assert h.start_enabled() is True
        assert h.readiness_var.get() == ""

    def test_release_still_evaluates_readiness(self):
        """The bypass re-runs the evaluation; it never force-enables."""
        h = _ReleaseHarness()
        h.file_paths = []
        h.set_controls_running(False)
        assert h.start_enabled() is False
        assert "No audio files added" in h.readiness_var.get()

    def test_dictation_lock_still_outranks_the_bypass(self):
        """The recording lock holds whatever the run-end path asks for."""
        h = _ReleaseHarness()
        h._recording_locked = True
        h.set_controls_running(False)
        assert h.start_enabled() is None


class TestTheSettingsWindowFollowsTheRun:
    """It opens during a run and shows the run's values as fixed, so the
    lock that freezes the rest of the window reaches inside it too."""

    def test_the_run_end_release_unlocks_it(self):
        h = _ReleaseHarness()
        h.set_controls_running(False)
        assert h.dialog_locked[-1] is False

    def test_locking_reaches_it(self):
        h = _ReleaseHarness()
        h._set_run_locked(True)
        assert h.dialog_locked[-1] is True
