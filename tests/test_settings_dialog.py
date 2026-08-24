"""Settings-dialog behavior that runs without a display.

The dialog widgets themselves never build under the headless tkinter stub,
so these tests cover the pure mappings and the var-level actions the dialog
wires: the speaker-count display, the availability hints, preset-card
selection, and Reset to recommended.
"""

import unittest

from hebrewscribe.app import TranscriberApp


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


if __name__ == "__main__":
    unittest.main()
