"""The transcribe command: parsing, exit codes, the cancel path, and the
host's behaviour — all against a monkeypatched worker."""

import queue
import sys
import threading
import wave
from pathlib import Path

import pytest

from hebrewscribe import cli


@pytest.fixture
def wav(tmp_path):
    p = tmp_path / "clip.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 16000)
    return p


def fake_worker(events):
    """A worker that replays *events* through the host and returns."""
    def run(host, opts, total):
        for kind, payload in events:
            host.post_event(kind, **payload)
    return run


DONE_OK = ("done", {"done_count": 1, "failed_count": 0, "cancelled": False,
                    "stopped": False, "show_warning": False})
DONE_FAILED = ("done", {"done_count": 0, "failed_count": 1, "cancelled": False,
                        "stopped": False, "show_warning": True})
DONE_CANCELLED = ("done", {"done_count": 0, "failed_count": 0,
                           "cancelled": True, "stopped": False,
                           "show_warning": False})


class TestParsing:
    def test_a_missing_file_fails(self, tmp_path, capsys):
        with pytest.raises(SystemExit) as e:
            cli.main(["transcribe", str(tmp_path / "absent.wav")])
        assert e.value.code == cli.EXIT_FAILED

    def test_an_unsupported_type_fails(self, tmp_path):
        p = tmp_path / "notes.txt"
        p.write_text("hello", encoding="utf-8")
        with pytest.raises(SystemExit) as e:
            cli.main(["transcribe", str(p)])
        assert e.value.code == cli.EXIT_FAILED

    def test_an_unknown_format_is_an_environment_error(self, wav):
        with pytest.raises(SystemExit) as e:
            cli.main(["transcribe", str(wav), "--formats", "docx"])
        assert e.value.code == cli.EXIT_ENVIRONMENT

    def test_bad_usage_exits_two(self):
        with pytest.raises(SystemExit) as e:
            cli.main(["transcribe"])  # no paths
        assert e.value.code == 2

    def test_default_model_follows_the_language(self):
        assert "ivrit-ai" in cli._default_model("he")
        assert "distil" in cli._default_model("en")


class TestExitCodes:
    def _run(self, wav, monkeypatch, events, argv_extra=()):
        monkeypatch.setattr(cli, "run_transcription_worker",
                            fake_worker(events))
        monkeypatch.setattr(cli, "_backend_or_exit",
                            lambda: "faster-whisper")
        return cli.main(["transcribe", str(wav), *argv_extra])

    def test_a_clean_run_exits_zero(self, wav, monkeypatch, capsys):
        assert self._run(wav, monkeypatch, [
            ("file_started", {"path": str(wav), "name": wav.name, "idx": 1,
                              "total": 1, "duration": 1.0,
                              "phase": "preparing"}),
            ("file_finished", {"path": str(wav), "language": "he",
                               "audio_seconds": 1.0}),
            DONE_OK,
        ]) == cli.EXIT_OK
        out = capsys.readouterr().out
        assert "[1/1] clip.wav" in out
        assert "Completed: 1. Failed: 0." in out

    def test_a_failed_file_exits_one(self, wav, monkeypatch):
        assert self._run(wav, monkeypatch, [
            ("file_failed", {"path": str(wav), "status": "Failed",
                             "progress_text": "--",
                             "error_message": "boom"}),
            DONE_FAILED,
        ]) == cli.EXIT_FAILED

    def test_a_fatal_run_exits_one(self, wav, monkeypatch):
        assert self._run(wav, monkeypatch, [
            ("failed", {"message": "engine exploded"}),
        ]) == cli.EXIT_FAILED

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

        def worker(host, opts, total):
            release.wait(10)
            host.post_event("done", done_count=0, failed_count=0,
                            cancelled=host.cancel_requested, stopped=False,
                            show_warning=False)

        monkeypatch.setattr(cli, "run_transcription_worker", worker)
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


class TestHost:
    def test_next_file_hands_out_each_path_once(self):
        h = cli._CliHost(["a", "b"])
        assert h.next_file() == "a"
        assert h.next_file() == "b"
        assert h.next_file() is None

    def test_run_total_stays_stable_as_files_are_taken(self):
        h = cli._CliHost(["a", "b", "c"])
        assert h.run_total() == 3
        h.next_file()
        assert h.run_total() == 3

    def test_events_are_queued_in_order(self):
        h = cli._CliHost([])
        h.post_event("log", message="one")
        h.post_event("log", message="two")
        assert h.events.get_nowait()[1]["message"] == "one"
        assert h.events.get_nowait()[1]["message"] == "two"


class TestGuiDefault:
    def test_no_arguments_launches_the_gui(self, monkeypatch):
        launched = []
        monkeypatch.setattr(cli, "_launch_gui",
                            lambda: launched.append(True) or 0)
        assert cli.main([]) == 0
        assert launched == [True]
