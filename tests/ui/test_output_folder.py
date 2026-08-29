"""Starting a run: the output folder is settled before any audio is read."""

import pytest

from hebrewscribe.core.worker import RunOptions


@pytest.fixture
def forget_folders():
    """A folder judged in one test is not remembered into the next."""
    from hebrewscribe.core import outputs
    outputs._KEEPS_EVERY_FILE.clear()
    yield
    outputs._KEEPS_EVERY_FILE.clear()


class _ReadyVar:
    """readiness_var, holding the empty string that means nothing is wrong."""

    def get(self):
        return ""


class _ValidateHarness:
    """Only what validate_before_run reads: nothing else is running, the app
    is ready, and the options name an output folder."""

    def __init__(self, output_dir):
        self.readiness_var = _ReadyVar()
        self.opts = RunOptions(
            backend="faster-whisper", model_spec="large-v3",
            output_dir=str(output_dir), language="he", task="transcribe",
            device="cpu", compute_type="int8", beam_size=1, vad_filter=True,
            condition_on_previous_text=False, batch_size=0, formats=["txt"])

    def _run_active(self):
        return False

    def _recording_active(self):
        return False

    def _selftest_active(self):
        return False

    def _check_readiness(self):
        pass

    def _confirm_first_download(self):
        return True

    def get_run_options(self):
        return self.opts


@pytest.mark.usefixtures("forget_folders")
class TestTheOutputFolderIsSettledBeforeTheRun:

    def test_a_folder_that_cannot_be_written_stops_the_run(self, tmp_path,
                                                           monkeypatch):
        import hebrewscribe.ui.app as app_mod
        shown = []
        monkeypatch.setattr(app_mod.messagebox, "showerror",
                            lambda *a, **kw: shown.append(a))

        def _denied(*args, **kwargs):
            raise PermissionError(13, "Permission denied")

        from hebrewscribe.core import utils as utils_mod
        monkeypatch.setattr(utils_mod, "open", _denied, raising=False)
        harness = _ValidateHarness(tmp_path / "out")
        assert app_mod.TranscriberApp.validate_before_run(harness) is None
        assert shown

    def test_a_writable_folder_lets_the_run_start(self, tmp_path):
        import hebrewscribe.ui.app as app_mod
        out = tmp_path / "out"
        harness = _ValidateHarness(out)
        assert (app_mod.TranscriberApp.validate_before_run(harness)
                is harness.opts)
        assert list(out.iterdir()) == []
