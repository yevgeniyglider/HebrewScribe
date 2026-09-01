"""The transcribe command: parsing, exit codes, the cancel path, and the
host's behaviour — all against a monkeypatched worker."""

import queue
import sys
import threading
from pathlib import Path

import pytest

from hebrewscribe import cli
from tests.helpers import write_wav


@pytest.fixture
def wav(tmp_path):
    return write_wav(tmp_path / "clip.wav")


def fake_worker(events):
    """A worker that replays *events* through the host and returns.

    It takes each file from the queue before replaying, exactly as the real
    worker does: taking a file is what marks it started, and "n of N" is read
    off the queue rather than off the events.
    """
    def run(host, opts):
        for kind, payload in events:
            if kind == "file_started":
                host.next_file()
            host.post_event(kind, **payload)
    return run


DONE_OK = ("done", {"done_count": 1, "failed_count": 0, "cancelled": False,
                    "stopped": False})
DONE_FAILED = ("done", {"done_count": 0, "failed_count": 1, "cancelled": False,
                        "stopped": False})
DONE_CANCELLED = ("done", {"done_count": 0, "failed_count": 0,
                           "cancelled": True, "stopped": False})


class TestParsing:
    """Everything checked before a run starts is bad usage, and says so.

    A script has only the exit code to go on. An argument the command could
    not use is exit 2, the same as any other usage error; exit 1 is reserved
    for a run that started and did not finish, so the two can be told apart.
    """

    def test_a_missing_file_is_bad_usage(self, tmp_path, capsys):
        with pytest.raises(SystemExit) as e:
            cli.main(["transcribe", str(tmp_path / "absent.wav")])
        assert e.value.code == cli.EXIT_ENVIRONMENT

    def test_an_unsupported_type_is_bad_usage(self, tmp_path):
        p = tmp_path / "notes.txt"
        p.write_text("hello", encoding="utf-8")
        with pytest.raises(SystemExit) as e:
            cli.main(["transcribe", str(p)])
        assert e.value.code == cli.EXIT_ENVIRONMENT

    def test_every_pre_flight_refusal_uses_the_same_code(self, tmp_path,
                                                         monkeypatch):
        """A missing file, an unsupported type, an unknown format and an
        unwritable output folder are one kind of problem; a script cannot
        act on them differently."""
        notes = tmp_path / "notes.txt"
        notes.write_text("hello", encoding="utf-8")
        wav = tmp_path / "clip.wav"
        wav.write_bytes(b"RIFF")
        monkeypatch.setattr(cli, "_backend_or_exit",
                            lambda: "faster-whisper")

        def refuse(path):
            raise OSError(13, "Permission denied")

        monkeypatch.setattr(cli, "probe_output_dir", refuse)
        codes = []
        for argv in (["transcribe", str(tmp_path / "absent.wav")],
                     ["transcribe", str(notes)],
                     ["transcribe", str(wav), "--formats", "docx"],
                     ["transcribe", str(wav), "-o", str(tmp_path / "out")]):
            with pytest.raises(SystemExit) as e:
                cli.main(argv)
            codes.append(e.value.code)
        assert codes == [cli.EXIT_ENVIRONMENT] * 4

    def test_an_unknown_format_is_an_environment_error(self, wav):
        with pytest.raises(SystemExit) as e:
            cli.main(["transcribe", str(wav), "--formats", "docx"])
        assert e.value.code == cli.EXIT_ENVIRONMENT

    def test_speakers_without_diarize_is_bad_usage(self, wav, capsys):
        """The count only steers the speaker pass; a run that silently
        dropped it would exit 0 with no labels in the output."""
        with pytest.raises(SystemExit) as e:
            cli.main(["transcribe", str(wav), "--speakers", "3"])
        assert e.value.code == cli.EXIT_ENVIRONMENT
        assert "--diarize" in capsys.readouterr().err

    def test_a_negative_speaker_count_is_bad_usage(self, wav):
        with pytest.raises(SystemExit) as e:
            cli.main(["transcribe", str(wav), "--diarize", "--speakers=-1"])
        assert e.value.code == cli.EXIT_ENVIRONMENT

    def test_bad_usage_exits_two(self):
        with pytest.raises(SystemExit) as e:
            cli.main(["transcribe"])  # no paths
        assert e.value.code == 2

    def test_default_model_follows_the_language(self):
        assert "ivrit-ai" in cli._default_model("he", "faster-whisper")
        assert "distil" in cli._default_model("en", "faster-whisper")

    def test_default_model_follows_the_engine(self):
        """A repository id is not loadable by openai-whisper, so its
        default must come from its own model list."""
        from hebrewscribe.core.models import OPENAI_MODELS
        picked = cli._default_model("he", "openai-whisper")
        assert picked in OPENAI_MODELS


class TestExitCodes:
    def _run(self, wav, monkeypatch, events, argv_extra=()):
        # The session imports the worker when the run starts, so the patch
        # goes on the worker module rather than on cli.
        monkeypatch.setattr("hebrewscribe.core.worker.run_transcription_worker",
                            fake_worker(events))
        monkeypatch.setattr(cli, "_backend_or_exit",
                            lambda: "faster-whisper")
        return cli.main(["transcribe", str(wav), *argv_extra])

    def test_a_clean_run_exits_zero(self, wav, monkeypatch, capsys):
        assert self._run(wav, monkeypatch, [
            ("file_started", {"path": str(wav), "name": wav.name,
                              "duration": 1.0, "phase": "preparing"}),
            ("file_finished", {"path": str(wav), "language": "he",
                               "audio_seconds": 1.0}),
            DONE_OK,
        ]) == cli.EXIT_OK
        out = capsys.readouterr().out
        assert "[1/1] clip.wav" in out
        assert "Completed: 1. Failed: 0." in out

    def test_a_failed_file_exits_one(self, wav, monkeypatch):
        assert self._run(wav, monkeypatch, [
            ("file_failed", {"path": str(wav), "status": "failed",
                             "error_message": "boom"}),
            DONE_FAILED,
        ]) == cli.EXIT_FAILED

    def test_a_fatal_run_exits_one(self, wav, monkeypatch):
        assert self._run(wav, monkeypatch, [
            ("failed", {"message": "engine exploded"}),
        ]) == cli.EXIT_FAILED

    def test_a_worker_crash_exits_one_with_a_message(self, wav, monkeypatch,
                                                     capsys):
        """A crash in the worker thread reaches the terminal as the
        session's fatal_error event, never as a silent exit."""
        def crashing_worker(host, opts):
            raise RuntimeError("boom")

        monkeypatch.setattr("hebrewscribe.core.worker.run_transcription_worker",
                            crashing_worker)
        monkeypatch.setattr(cli, "_backend_or_exit",
                            lambda: "faster-whisper")
        assert cli.main(["transcribe", str(wav)]) == cli.EXIT_FAILED
        assert "internal error" in capsys.readouterr().err.lower()

    def test_a_cancelled_run_exits_130(self, wav, monkeypatch):
        assert self._run(wav, monkeypatch, [
            DONE_CANCELLED,
        ]) == cli.EXIT_CANCELLED

    def test_no_backend_exits_two_and_names_the_extra(self, wav, monkeypatch,
                                                      capsys):
        import importlib.util
        real = importlib.util.find_spec
        monkeypatch.setattr(importlib.util, "find_spec",
                            lambda name, *a: None
                            if name in ("faster_whisper", "whisper")
                            else real(name, *a))
        with pytest.raises(SystemExit) as e:
            cli.main(["transcribe", str(wav)])
        assert e.value.code == cli.EXIT_ENVIRONMENT
        assert "hebrewscribe[faster]" in capsys.readouterr().err


class TestCancelPath:
    def test_first_interrupt_requests_cancel(self, wav, monkeypatch, capsys):
        """The first Ctrl+C asks the run to stop; the run then ends with a
        cancelled done, and the exit code says so."""
        release = threading.Event()

        def worker(host, opts):
            release.wait(10)
            host.post_event("done", done_count=0, failed_count=0,
                            cancelled=host.cancel_requested, stopped=False)

        monkeypatch.setattr("hebrewscribe.core.worker.run_transcription_worker",
                            worker)
        monkeypatch.setattr(cli, "_backend_or_exit",
                            lambda: "faster-whisper")

        real_get = queue.Queue.get
        fired = {"n": 0}

        def interrupting_get(self, *a, **kw):
            if not fired["n"]:
                fired["n"] = 1
                release.set()
                raise KeyboardInterrupt
            return real_get(self, *a, **kw)

        monkeypatch.setattr(queue.Queue, "get", interrupting_get)
        code = cli.main(["transcribe", str(wav)])
        assert code == cli.EXIT_CANCELLED
        assert "Cancelling" in capsys.readouterr().err


class TestConsoleEncoding:
    def test_a_hebrew_name_survives_a_console_that_cannot_encode_it(
            self, tmp_path):
        """Redirected output on Windows arrives through a legacy code page;
        printing a Hebrew file name must degrade, never end the batch."""
        import subprocess
        clip = write_wav(tmp_path / "שיחה.wav")
        script = tmp_path / "run_cli.py"
        script.write_text(
            "import sys\n"
            "import hebrewscribe.cli as cli\n"
            "import hebrewscribe.core.worker as worker\n"
            "def fake(host, opts):\n"
            "    path = sys.argv[1]\n"
            "    from pathlib import Path\n"
            "    host.next_file()\n"
            "    host.post_event('file_started', path=path,\n"
            "                    name=Path(path).name,\n"
            "                    duration=1.0, phase='preparing')\n"
            "    host.post_event('done', done_count=1, failed_count=0,\n"
            "                    cancelled=False, stopped=False)\n"
            "worker.run_transcription_worker = fake\n"
            "cli._backend_or_exit = lambda: 'faster-whisper'\n"
            "raise SystemExit(cli.main(['transcribe', sys.argv[1]]))\n",
            encoding="utf-8")
        import os
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "cp1252"
        env.pop("PYTHONUTF8", None)
        result = subprocess.run(
            [sys.executable, str(script), str(clip)],
            capture_output=True, text=True, env=env,
            cwd=str(Path(__file__).parent.parent.parent), timeout=60)
        assert result.returncode == 0, result.stderr
        assert "[1/1]" in result.stdout


class TestGuiDefault:
    def test_no_arguments_launches_the_gui(self, monkeypatch):
        launched = []
        monkeypatch.setattr(cli, "_launch_gui",
                            lambda: launched.append(True) or 0)
        assert cli.main([]) == 0
        assert launched == [True]


class TestModuleEntryPoint:
    def test_python_dash_m_runs_the_same_command(self, tmp_path):
        """``python -m hebrewscribe`` and the installed command share one
        entry point, so ``transcribe`` runs a batch either way instead of
        opening a window."""
        import subprocess
        result = subprocess.run(
            [sys.executable, "-m", "hebrewscribe", "transcribe",
             str(tmp_path / "absent.wav")],
            capture_output=True, text=True,
            cwd=str(Path(__file__).parent.parent.parent), timeout=60)
        assert result.returncode == cli.EXIT_ENVIRONMENT
        assert "Not a file" in result.stderr
