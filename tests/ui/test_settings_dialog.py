"""Settings-window behaviour that runs without a display.

The window's subject is the computer: what it transcribes with, whether it
may sleep, and where its models are kept. Its widgets never build under the
headless tkinter stub, so these tests cover the pure mappings and the
var-level actions it wires: the availability hints, the engine and precision
displays, the reset, the collapsing sections and the state a run holds.
"""

import unittest

from hebrewscribe.ui.app import TranscriberApp
from hebrewscribe.core.utils import OUTPUT_FORMATS


class _FakeVar:
    def __init__(self, value=""):
        self._value = value

    def get(self):
        return self._value

    def set(self, value):
        self._value = value


class _ResetHarness:
    """Carries every var _reset_to_recommended touches, plus the real
    preset-application path so the four fine-tune values reset too."""

    _DIARIZE_DEVICE_DISPLAY = TranscriberApp._DIARIZE_DEVICE_DISPLAY
    SPEED_PRESETS = TranscriberApp.SPEED_PRESETS
    _apply_speed_preset = TranscriberApp._apply_speed_preset
    _reset_to_recommended = TranscriberApp._reset_to_recommended

    def __init__(self):
        self.speed_preset_var = _FakeVar("fast")
        self.beam_size_var = _FakeVar("1")
        self.vad_var = _FakeVar(False)
        self.condition_on_previous_text_var = _FakeVar(False)
        self.batch_size_var = _FakeVar("4")
        self.task_var = _FakeVar("translate")
        self.device_var = _FakeVar("cuda")
        self.compute_type_var = _FakeVar("float32")
        self.format_vars = {"txt": _FakeVar(False), "srt": _FakeVar(False),
                            "json": _FakeVar(True)}
        self.num_speakers_var = _FakeVar("3")
        self.diarize_var = _FakeVar(True)
        self.diarize_device_var = _FakeVar("cpu")
        self._diarize_device_display_var = _FakeVar("CPU")
        self.overwrite_outputs_var = _FakeVar(True)
        self._experimental_recording_var = _FakeVar(True)
        self.saved = 0

    def save_config_from_ui(self):
        self.saved += 1


class TestInstallHint(unittest.TestCase):
    def test_source_install_gets_the_command(self):
        self.assertEqual(
            TranscriberApp._install_hint("pip install example", frozen=False),
            "Requires: pip install example")

    def test_frozen_build_gets_a_plain_sentence(self):
        hint = TranscriberApp._install_hint("pip install example", frozen=True)
        self.assertEqual(hint, "Not included in this installation.")
        self.assertNotIn("pip", hint)


class TestPresetSelection(unittest.TestCase):
    def test_choosing_an_accuracy_item_applies_its_preset(self):
        h = _ResetHarness()
        TranscriberApp._select_speed_preset(h, "quality")
        self.assertEqual(h.speed_preset_var.get(), "quality")
        self.assertEqual(h.beam_size_var.get(), "5")
        self.assertTrue(h.vad_var.get())
        self.assertTrue(h.condition_on_previous_text_var.get())
        self.assertEqual(h.batch_size_var.get(), "0")


class TestResetToRecommended(unittest.TestCase):
    def setUp(self):
        self.h = _ResetHarness()
        TranscriberApp._reset_to_recommended(self.h)

    def test_preset_and_its_four_values_reset(self):
        self.assertEqual(self.h.speed_preset_var.get(), "quality")
        self.assertEqual(self.h.beam_size_var.get(), "5")
        self.assertTrue(self.h.vad_var.get())
        self.assertTrue(self.h.condition_on_previous_text_var.get())
        self.assertEqual(self.h.batch_size_var.get(), "0")

    def test_task_device_and_precision_reset(self):
        self.assertEqual(self.h.task_var.get(), "transcribe")
        self.assertEqual(self.h.device_var.get(), "auto")
        self.assertEqual(self.h.compute_type_var.get(), "auto")

    def test_formats_reset_to_first_run_set(self):
        self.assertTrue(self.h.format_vars["txt"].get())
        self.assertTrue(self.h.format_vars["srt"].get())
        self.assertFalse(self.h.format_vars["json"].get())

    def test_speakers_reset_including_the_device_display(self):
        self.assertEqual(self.h.num_speakers_var.get(), "0")
        self.assertEqual(self.h.diarize_device_var.get(), "auto")

    def test_the_speaker_toggle_resets_with_the_count(self):
        """They are one choice on the run card, so a reset that moved only
        the count would leave a state the menu never offered."""
        self.assertFalse(self.h.diarize_var.get())
        self.assertEqual(self.h._diarize_device_display_var.get(),
                         "Auto (MPS)")

    def test_overwrite_resets_and_the_change_is_saved(self):
        self.assertFalse(self.h.overwrite_outputs_var.get())
        self.assertEqual(self.h.saved, 1)

    def test_live_recording_opt_in_is_not_touched(self):
        self.assertTrue(self.h._experimental_recording_var.get())


class _EngineDisplayHarness:
    """Carries what the device/precision display handlers read and write."""

    _AUTO_CHOICE_DISPLAY = TranscriberApp._AUTO_CHOICE_DISPLAY

    def __init__(self, display):
        self._device_display_var = _FakeVar(display)
        self._compute_display_var = _FakeVar(display)
        self.device_var = _FakeVar("")
        self.compute_type_var = _FakeVar("")


class TestEngineChoiceDisplayMapping(unittest.TestCase):
    def test_automatic_maps_back_to_auto_for_the_device(self):
        h = _EngineDisplayHarness("Automatic")
        TranscriberApp._on_device_display_changed(h)
        self.assertEqual(h.device_var.get(), "auto")

    def test_automatic_maps_back_to_auto_for_the_precision(self):
        h = _EngineDisplayHarness("Automatic")
        TranscriberApp._on_compute_display_changed(h)
        self.assertEqual(h.compute_type_var.get(), "auto")

    def test_raw_device_value_passes_through(self):
        h = _EngineDisplayHarness("cuda")
        TranscriberApp._on_device_display_changed(h)
        self.assertEqual(h.device_var.get(), "cuda")

    def test_raw_precision_value_passes_through(self):
        h = _EngineDisplayHarness("int8_float16")
        TranscriberApp._on_compute_display_changed(h)
        self.assertEqual(h.compute_type_var.get(), "int8_float16")

    def test_round_trip_preserves_every_offered_value(self):
        display_of = TranscriberApp._AUTO_CHOICE_DISPLAY
        for value in ("auto", "cpu", "cuda"):
            h = _EngineDisplayHarness(display_of.get(value, value))
            TranscriberApp._on_device_display_changed(h)
            self.assertEqual(h.device_var.get(), value)
        for value in ("auto", "default", "int8", "int8_float16",
                      "float16", "float32"):
            h = _EngineDisplayHarness(display_of.get(value, value))
            TranscriberApp._on_compute_display_changed(h)
            self.assertEqual(h.compute_type_var.get(), value)


class _ResetHarnessWithEngineDisplays(_ResetHarness):
    _AUTO_CHOICE_DISPLAY = TranscriberApp._AUTO_CHOICE_DISPLAY

    def __init__(self):
        super().__init__()
        self._device_display_var = _FakeVar("cuda")
        self._compute_display_var = _FakeVar("float32")


class TestResetReseedsEngineDisplays(unittest.TestCase):
    def test_reset_reseeds_both_displays_and_keeps_the_codes_raw(self):
        h = _ResetHarnessWithEngineDisplays()
        TranscriberApp._reset_to_recommended(h)
        self.assertEqual(h._device_display_var.get(), "Automatic")
        self.assertEqual(h._compute_display_var.get(), "Automatic")
        self.assertEqual(h.device_var.get(), "auto")
        self.assertEqual(h.compute_type_var.get(), "auto")


class _FakeWidget:
    """Records geometry and configure calls for structural assertions."""

    def __init__(self, managed=False, reqheight=0, height=0):
        self.pack_calls = []
        self.forget_calls = 0
        self.grid_calls = 0
        self.grid_remove_calls = 0
        self.config = {}
        self._managed = managed
        self._reqheight = reqheight
        self._height = height

    def pack(self, **kwargs):
        self.pack_calls.append(kwargs)
        self._managed = True

    def pack_forget(self):
        self.forget_calls += 1
        self._managed = False

    def grid(self, **kwargs):
        self.grid_calls += 1
        self._managed = True

    def grid_remove(self):
        self.grid_remove_calls += 1
        self._managed = False

    def configure(self, **kwargs):
        self.config.update(kwargs)

    def winfo_manager(self):
        return "pack" if self._managed else ""

    def winfo_reqheight(self):
        return self._reqheight

    def winfo_height(self):
        return self._height


class _ToggleHarness:
    """A collapsed section as _build_advanced_dialog registers it."""

    _toggle_adv_section = TranscriberApp._toggle_adv_section

    def __init__(self):
        self.row = _FakeWidget()
        self.marker = _FakeWidget()
        self.preview = _FakeWidget(managed=True)
        self.panel = _FakeWidget()
        self._adv_sections = {
            "finetune": (self.row, self.marker, self.preview, self.panel),
        }
        self._adv_dialog = type(
            "FakeDialog", (), {"winfo_viewable": lambda self: False})()

    def _s(self, px):
        return px


class TestToggleAdvSection(unittest.TestCase):
    def test_opening_packs_the_panel_after_the_row(self):
        h = _ToggleHarness()
        TranscriberApp._toggle_adv_section(h, "finetune")
        self.assertEqual(len(h.panel.pack_calls), 1)
        self.assertIs(h.panel.pack_calls[0].get("after"), h.row)
        self.assertEqual(h.marker.config.get("text"), "▾")
        self.assertEqual(h.preview.grid_remove_calls, 1)

    def test_closing_restores_the_collapsed_state(self):
        h = _ToggleHarness()
        TranscriberApp._toggle_adv_section(h, "finetune")
        TranscriberApp._toggle_adv_section(h, "finetune")
        self.assertEqual(h.panel.forget_calls, 1)
        self.assertEqual(h.marker.config.get("text"), "▸")
        self.assertEqual(h.preview.grid_calls, 1)


class _StateWidget:
    """A control that remembers the state it was configured with."""

    def __init__(self, state="normal"):
        self._state = state

    def cget(self, option):
        return self._state

    def configure(self, **kwargs):
        self._state = kwargs["state"]


class _LockHarness:
    """The dialog reduced to what _set_dialog_locked touches."""

    _set_dialog_locked = TranscriberApp._set_dialog_locked
    _apply_engine_settings = TranscriberApp._apply_engine_settings

    def __init__(self, widgets):
        self._adv_locked_note = _FakeWidget()
        self._adv_subtitle = _FakeWidget(managed=True)
        self._adv_header = _FakeWidget(managed=True)
        self._chip_parts = {}
        self._adv_inputs = TranscriberApp._free_states(widgets)

    def _s(self, px):
        return px


class TestTheSettingsARunHasFixed(unittest.TestCase):
    """A run fixes its settings, so the dialog shows them rather than
    offering them — and hands each control back the way it was."""

    def test_each_control_is_recorded_with_its_own_state(self):
        widgets = [_StateWidget("normal"), _StateWidget("readonly"),
                   _StateWidget("disabled")]
        recorded = TranscriberApp._free_states(widgets)
        self.assertEqual([state for _w, state in recorded],
                         ["normal", "readonly", "disabled"])

    def test_a_control_this_installation_lacks_is_left_out(self):
        self.assertEqual(TranscriberApp._free_states([None]), [])

    def test_a_run_shows_every_value_rather_than_offering_it(self):
        entry, combo = _StateWidget("normal"), _StateWidget("readonly")
        h = _LockHarness([entry, combo])
        TranscriberApp._set_dialog_locked(h, True)
        self.assertEqual(entry.cget("state"), "disabled")
        self.assertEqual(combo.cget("state"), "disabled")

    def test_a_list_that_only_offers_choices_stays_that_way(self):
        """The engine, device and precision lists choose from what they
        offer. Freed to "normal" they become free-text fields, and what
        is typed there is what the next run is launched with."""
        combo = _StateWidget("readonly")
        h = _LockHarness([combo])
        TranscriberApp._set_dialog_locked(h, True)
        TranscriberApp._set_dialog_locked(h, False)
        self.assertEqual(combo.cget("state"), "readonly")

    def test_a_control_this_computer_cannot_use_stays_unavailable(self):
        combo = _StateWidget("disabled")
        h = _LockHarness([combo])
        TranscriberApp._set_dialog_locked(h, True)
        TranscriberApp._set_dialog_locked(h, False)
        self.assertEqual(combo.cget("state"), "disabled")

    def test_an_ordinary_field_is_editable_again(self):
        entry = _StateWidget("normal")
        h = _LockHarness([entry])
        TranscriberApp._set_dialog_locked(h, True)
        TranscriberApp._set_dialog_locked(h, False)
        self.assertEqual(entry.cget("state"), "normal")

    def test_the_note_appears_under_the_header_and_leaves_again(self):
        h = _LockHarness([_StateWidget("normal")])
        TranscriberApp._set_dialog_locked(h, True)
        self.assertEqual(len(h._adv_locked_note.pack_calls), 1)
        self.assertIs(h._adv_locked_note.pack_calls[0].get("after"),
                      h._adv_header)
        TranscriberApp._set_dialog_locked(h, False)
        self.assertEqual(h._adv_locked_note.forget_calls, 1)

    def test_the_subtitle_stays_through_a_run(self):
        """It says what the window is for, which a run does not change."""
        h = _LockHarness([_StateWidget("normal")])
        TranscriberApp._set_dialog_locked(h, True)
        self.assertEqual(h._adv_subtitle.forget_calls, 0)
        self.assertEqual(h._adv_subtitle.winfo_manager(), "pack")


class _ScrollHarness:
    """The three widgets _update_adv_scroll_visibility reads."""

    _update_adv_scroll_visibility = TranscriberApp._update_adv_scroll_visibility

    def __init__(self, body_req, canvas_h, bar_shown):
        self._adv_body = _FakeWidget(reqheight=body_req)
        self._adv_canvas = _FakeWidget(height=canvas_h)
        self._adv_scroll = _FakeWidget(managed=bar_shown)


class TestAdvScrollVisibility(unittest.TestCase):
    def test_overflow_shows_the_bar_before_the_canvas(self):
        h = _ScrollHarness(body_req=900, canvas_h=500, bar_shown=False)
        TranscriberApp._update_adv_scroll_visibility(h)
        self.assertEqual(len(h._adv_scroll.pack_calls), 1)
        call = h._adv_scroll.pack_calls[0]
        self.assertIs(call.get("before"), h._adv_canvas)
        self.assertEqual(call.get("side"), "right")
        self.assertEqual(call.get("fill"), "y")

    def test_a_fitting_body_hides_the_bar(self):
        h = _ScrollHarness(body_req=400, canvas_h=500, bar_shown=True)
        TranscriberApp._update_adv_scroll_visibility(h)
        self.assertEqual(h._adv_scroll.forget_calls, 1)

    def test_an_exact_fit_needs_no_bar(self):
        h = _ScrollHarness(body_req=500, canvas_h=500, bar_shown=True)
        TranscriberApp._update_adv_scroll_visibility(h)
        self.assertEqual(h._adv_scroll.forget_calls, 1)

    def test_a_settled_state_touches_nothing(self):
        shown = _ScrollHarness(body_req=900, canvas_h=500, bar_shown=True)
        TranscriberApp._update_adv_scroll_visibility(shown)
        hidden = _ScrollHarness(body_req=400, canvas_h=500, bar_shown=False)
        TranscriberApp._update_adv_scroll_visibility(hidden)
        for h in (shown, hidden):
            self.assertEqual(h._adv_scroll.pack_calls, [])
            self.assertEqual(h._adv_scroll.forget_calls, 0)


if __name__ == "__main__":
    unittest.main()
