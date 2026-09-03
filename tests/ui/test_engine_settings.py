"""The fine-tune controls follow the engine that reads them.

Precision, batch size and silence skipping are offered under an engine that
reads them and shown disabled under one that ignores them. One owner sets
their state, and a run ending hands back only what the engine reads.
Headless: the harness carries what the two borrowed methods touch.
"""

import ast
import inspect
import unittest

from hebrewscribe.ui.app import TranscriberApp


class _FakeVar:
    def __init__(self, value=""):
        self._value = value

    def get(self):
        return self._value

    def set(self, value):
        self._value = value


class _StateWidget:
    """A control that remembers the state it was configured with."""

    def __init__(self, state="normal"):
        self._state = state

    def cget(self, option):
        return self._state

    def configure(self, **kwargs):
        self._state = kwargs["state"]


class _Inert:
    def pack(self, **kwargs):
        pass

    def pack_forget(self):
        pass

    def winfo_manager(self):
        return ""


class _EngineControlsHarness:
    """The dialog reduced to what the engine choice and the run lock touch."""

    _set_dialog_locked = TranscriberApp._set_dialog_locked
    _apply_engine_settings = TranscriberApp._apply_engine_settings

    def __init__(self, backend):
        self.backend_var = _FakeVar(backend)
        self._run_locked = False
        self._adv_locked_note = _Inert()
        self._adv_header = _Inert()
        self._chip_parts = {}
        self.compute_combo = _StateWidget("readonly")
        self.batch_size_entry = _StateWidget("normal")
        self.vad_check = _StateWidget("normal")
        self.beam_entry = _StateWidget("normal")
        self._adv_inputs = TranscriberApp._free_states([
            self.compute_combo, self.batch_size_entry, self.vad_check,
            self.beam_entry])
        self._engine_read_controls = [
            (option, widget, free) for option, (widget, free) in zip(
                ("compute_type", "batch_size", "vad_filter"),
                TranscriberApp._free_states([
                    self.compute_combo, self.batch_size_entry,
                    self.vad_check]))]

    def _s(self, px):
        return px

    def run(self, locked):
        """What a run does to the dialog at Start and at the end."""
        self._run_locked = locked
        self._set_dialog_locked(locked)

    def states(self):
        return (self.compute_combo.cget("state"),
                self.batch_size_entry.cget("state"),
                self.vad_check.cget("state"))


class TestTheControlsFollowTheEngine(unittest.TestCase):

    def test_an_engine_that_ignores_a_control_shows_it_disabled(self):
        h = _EngineControlsHarness("openai-whisper")
        h._apply_engine_settings()
        self.assertEqual(h.states(), ("disabled", "disabled", "disabled"))
        self.assertEqual(h.beam_entry.cget("state"), "normal")

    def test_an_engine_that_reads_them_offers_them(self):
        h = _EngineControlsHarness("faster-whisper")
        h._apply_engine_settings()
        self.assertEqual(h.states(), ("readonly", "normal", "normal"))

    def test_choosing_another_engine_moves_them(self):
        h = _EngineControlsHarness("openai-whisper")
        h._apply_engine_settings()
        h.backend_var.set("faster-whisper")
        h._apply_engine_settings()
        self.assertEqual(h.states(), ("readonly", "normal", "normal"))

    def test_a_control_the_engine_ignores_stays_disabled_when_a_run_ends(self):
        """Select openai-whisper, start, finish: the three are still
        disabled, and the control every engine reads is free again."""
        h = _EngineControlsHarness("openai-whisper")
        h._apply_engine_settings()
        h.run(True)
        self.assertEqual(h.states(), ("disabled", "disabled", "disabled"))
        self.assertEqual(h.beam_entry.cget("state"), "disabled")
        h.run(False)
        self.assertEqual(h.states(), ("disabled", "disabled", "disabled"))
        self.assertEqual(h.beam_entry.cget("state"), "normal")

    def test_a_run_ending_hands_back_what_the_engine_reads(self):
        h = _EngineControlsHarness("faster-whisper")
        h._apply_engine_settings()
        h.run(True)
        h.run(False)
        self.assertEqual(h.states(), ("readonly", "normal", "normal"))

    def test_nothing_moves_while_a_run_holds_the_controls(self):
        h = _EngineControlsHarness("faster-whisper")
        h.run(True)
        h.backend_var.set("openai-whisper")
        h._apply_engine_settings()
        self.assertEqual(h.states(), ("disabled", "disabled", "disabled"))
        self.assertEqual(h.beam_entry.cget("state"), "disabled")

    def test_the_controls_are_disabled_never_hidden(self):
        source = inspect.getsource(TranscriberApp._apply_engine_settings)
        tree = ast.parse(source.lstrip().replace("\n    ", "\n"))
        called = {node.func.attr for node in ast.walk(tree)
                  if isinstance(node, ast.Call)
                  and isinstance(node.func, ast.Attribute)}
        for hiding in ("pack_forget", "grid_remove", "grid_forget",
                       "place_forget"):
            self.assertNotIn(hiding, called)


if __name__ == "__main__":
    unittest.main()
