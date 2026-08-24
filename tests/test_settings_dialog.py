"""Settings-dialog behavior that runs without a display.

The dialog widgets themselves never build under the headless tkinter stub,
so these tests cover the pure mappings and the var-level actions the dialog
wires: the speaker-count display, the availability hints, preset-card
selection, and Reset to recommended.
"""

import unittest

from hebrewscribe.app import TranscriberApp
from hebrewscribe.utils import OUTPUT_FORMATS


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

    _CONFIG_DEFAULTS = TranscriberApp._CONFIG_DEFAULTS
    _DIARIZE_DEVICE_DISPLAY = TranscriberApp._DIARIZE_DEVICE_DISPLAY
    _SPEAKERS_AUTO_LABEL = TranscriberApp._SPEAKERS_AUTO_LABEL
    SPEED_PRESETS = TranscriberApp.SPEED_PRESETS
    PRESET_DESCRIPTIONS = TranscriberApp.PRESET_DESCRIPTIONS
    _speakers_display_from_value = staticmethod(
        TranscriberApp._speakers_display_from_value)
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
        self._speakers_display_var = _FakeVar("3")
        self.diarize_device_var = _FakeVar("cpu")
        self._diarize_device_display_var = _FakeVar("CPU")
        self.overwrite_outputs_var = _FakeVar(True)
        self._experimental_recording_var = _FakeVar(True)
        self.saved = 0

    def save_config_from_ui(self):
        self.saved += 1


class TestSpeakersDisplayMapping(unittest.TestCase):
    def test_zero_displays_as_automatic(self):
        self.assertEqual(
            TranscriberApp._speakers_display_from_value("0"), "Automatic")

    def test_positive_count_displays_as_itself(self):
        self.assertEqual(TranscriberApp._speakers_display_from_value("3"), "3")

    def test_junk_displays_as_automatic(self):
        self.assertEqual(
            TranscriberApp._speakers_display_from_value("x"), "Automatic")

    def test_automatic_maps_back_to_zero(self):
        self.assertEqual(
            TranscriberApp._speakers_value_from_display("Automatic"), "0")

    def test_count_maps_back_to_itself(self):
        self.assertEqual(
            TranscriberApp._speakers_value_from_display("4"), "4")

    def test_round_trip_preserves_every_offered_value(self):
        for value in ["0"] + [str(n) for n in range(1, 11)]:
            display = TranscriberApp._speakers_display_from_value(value)
            self.assertEqual(
                TranscriberApp._speakers_value_from_display(display), value)


class TestInstallHint(unittest.TestCase):
    def test_source_install_gets_the_command(self):
        self.assertEqual(
            TranscriberApp._install_hint("pip install example", frozen=False),
            "Requires: pip install example")

    def test_frozen_build_gets_a_plain_sentence(self):
        hint = TranscriberApp._install_hint("pip install example", frozen=True)
        self.assertEqual(hint, "Not included in this installation.")
        self.assertNotIn("pip", hint)


class TestPresetCardSelection(unittest.TestCase):
    def test_selecting_a_card_applies_its_preset(self):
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

    def test_speakers_reset_including_the_display(self):
        self.assertEqual(self.h.num_speakers_var.get(), "0")
        self.assertEqual(self.h._speakers_display_var.get(), "Automatic")
        self.assertEqual(self.h.diarize_device_var.get(), "auto")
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


class _ReceiptHarness:
    """Carries the four choices the receipt line reads."""

    _PRESET_DISPLAY = TranscriberApp._PRESET_DISPLAY
    _FORMAT_SHORT = TranscriberApp._FORMAT_SHORT
    _SPEAKERS_AUTO_LABEL = TranscriberApp._SPEAKERS_AUTO_LABEL
    _speakers_display_from_value = staticmethod(
        TranscriberApp._speakers_display_from_value)
    _settings_receipt_text = TranscriberApp._settings_receipt_text
    _update_settings_receipt = TranscriberApp._update_settings_receipt

    def __init__(self):
        self.speed_preset_var = _FakeVar("quality")
        self.task_var = _FakeVar("transcribe")
        self.num_speakers_var = _FakeVar("0")
        self.format_vars = {"txt": _FakeVar(True), "srt": _FakeVar(True),
                            "json": _FakeVar(False)}


class TestSettingsReceipt(unittest.TestCase):
    def test_first_run_choices_compose_the_expected_line(self):
        h = _ReceiptHarness()
        self.assertEqual(
            TranscriberApp._settings_receipt_text(h),
            "Now: Most accurate · Text + Subtitles · "
            "Spoken language kept · Speakers automatic")

    def test_a_hand_edit_reads_as_custom(self):
        h = _ReceiptHarness()
        h.speed_preset_var.set("custom")
        self.assertIn("Custom (set in Fine-tune)",
                      TranscriberApp._settings_receipt_text(h))

    def test_translation_reads_as_translated(self):
        h = _ReceiptHarness()
        h.task_var.set("translate")
        self.assertIn("Translated to English",
                      TranscriberApp._settings_receipt_text(h))

    def test_a_speaker_count_is_named(self):
        h = _ReceiptHarness()
        h.num_speakers_var.set("3")
        self.assertIn("Speakers: 3", TranscriberApp._settings_receipt_text(h))

    def test_junk_speaker_count_reads_as_automatic(self):
        h = _ReceiptHarness()
        h.num_speakers_var.set("x")
        self.assertIn("Speakers automatic",
                      TranscriberApp._settings_receipt_text(h))

    def test_no_formats_uses_the_readiness_bar_phrase(self):
        h = _ReceiptHarness()
        for var in h.format_vars.values():
            var.set(False)
        self.assertIn("No output format selected",
                      TranscriberApp._settings_receipt_text(h))

    def test_a_single_format_is_named_alone(self):
        h = _ReceiptHarness()
        h.format_vars["txt"].set(False)
        h.format_vars["srt"].set(False)
        h.format_vars["json"].set(True)
        self.assertIn("· Data file ·", TranscriberApp._settings_receipt_text(h))

    def test_update_is_a_no_op_before_the_dialog_builds(self):
        h = _ReceiptHarness()
        TranscriberApp._update_settings_receipt(h)  # must not raise
        h._settings_receipt_var = _FakeVar("")
        TranscriberApp._update_settings_receipt(h)
        self.assertEqual(h._settings_receipt_var.get(),
                         TranscriberApp._settings_receipt_text(h))

    def test_display_tables_cover_exactly_the_offered_values(self):
        self.assertEqual(set(TranscriberApp._PRESET_DISPLAY),
                         set(TranscriberApp.SPEED_PRESETS) | {"custom"})
        self.assertEqual(set(TranscriberApp._FORMAT_SHORT),
                         set(OUTPUT_FORMATS))


class _FakeWidget:
    """Records pack/pack_forget/configure calls for structural assertions."""

    def __init__(self, managed=False, reqheight=0, height=0):
        self.pack_calls = []
        self.forget_calls = 0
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
        self.title = _FakeWidget()
        self.preview = _FakeWidget(managed=True)
        self.panel = _FakeWidget()
        self._adv_sections = {
            "finetune": (self.row, self.title, self.preview, self.panel,
                         "Fine-tune (advanced)"),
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
        self.assertEqual(h.title.config.get("text"),
                         "▾ Fine-tune (advanced)")
        self.assertEqual(h.preview.forget_calls, 1)

    def test_closing_restores_the_collapsed_state(self):
        h = _ToggleHarness()
        TranscriberApp._toggle_adv_section(h, "finetune")
        TranscriberApp._toggle_adv_section(h, "finetune")
        self.assertEqual(h.panel.forget_calls, 1)
        self.assertEqual(h.title.config.get("text"),
                         "▸ Fine-tune (advanced)")
        self.assertEqual(len(h.preview.pack_calls), 1)
        self.assertIs(h.preview.pack_calls[0].get("after"), h.title)
        self.assertEqual(h.preview.pack_calls[0].get("side"), "left")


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
