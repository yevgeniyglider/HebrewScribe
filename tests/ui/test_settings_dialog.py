"""Settings-dialog behavior that runs without a display.

The dialog widgets themselves never build under the headless tkinter stub,
so these tests cover the pure mappings and the var-level actions the dialog
wires: the sentence phrases and their menus, the availability hints, and
Reset to recommended.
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


class _SentenceHarness:
    """Carries the vars the sentence phrases and segments read."""

    _PRESET_PHRASES = TranscriberApp._PRESET_PHRASES
    _FORMAT_SHORT = TranscriberApp._FORMAT_SHORT
    _accuracy_phrase = TranscriberApp._accuracy_phrase
    _formats_phrase = TranscriberApp._formats_phrase
    _translation_phrase = TranscriberApp._translation_phrase
    _speakers_phrase = TranscriberApp._speakers_phrase
    _speakers_within_menu = TranscriberApp._speakers_within_menu
    _overwrite_phrase = TranscriberApp._overwrite_phrase
    _sentence1_segments = TranscriberApp._sentence1_segments
    _sentence2_segments = TranscriberApp._sentence2_segments
    _choose_translation = TranscriberApp._choose_translation
    _choose_speakers = TranscriberApp._choose_speakers
    _choose_overwrite = TranscriberApp._choose_overwrite
    _toggle_format = TranscriberApp._toggle_format

    def __init__(self):
        self.speed_preset_var = _FakeVar("quality")
        self.task_var = _FakeVar("transcribe")
        self.num_speakers_var = _FakeVar("0")
        self.format_vars = {"txt": _FakeVar(True), "srt": _FakeVar(True),
                            "json": _FakeVar(False)}
        self.overwrite_outputs_var = _FakeVar(False)
        self.saved = 0

    def save_config_from_ui(self):
        self.saved += 1


def _sentence_text(segments):
    return "".join(text for text, _chip in segments)


def _chip_keys(segments):
    return [chip for _text, chip in segments if chip is not None]


class TestSentencePhrases(unittest.TestCase):
    def test_accuracy_phrase_per_preset(self):
        h = _SentenceHarness()
        expected = {
            "fast": "as fast as possible",
            "balanced": "with balanced speed and accuracy",
            "quality": "as accurately as possible",
            "custom": "with custom fine-tune settings",
        }
        for preset, phrase in expected.items():
            h.speed_preset_var.set(preset)
            self.assertEqual(TranscriberApp._accuracy_phrase(h), phrase)

    def test_unknown_preset_reads_as_custom(self):
        h = _SentenceHarness()
        h.speed_preset_var.set("nonsense")
        self.assertEqual(TranscriberApp._accuracy_phrase(h),
                         "with custom fine-tune settings")

    def test_formats_phrase_composes_from_the_checked_set(self):
        h = _SentenceHarness()
        self.assertEqual(TranscriberApp._formats_phrase(h),
                         "Text + Subtitles")
        h.format_vars["json"].set(True)
        self.assertEqual(TranscriberApp._formats_phrase(h),
                         "Text + Subtitles + Data file")
        h.format_vars["txt"].set(False)
        h.format_vars["srt"].set(False)
        self.assertEqual(TranscriberApp._formats_phrase(h), "Data file")

    def test_no_checked_format_has_a_non_blank_wording(self):
        h = _SentenceHarness()
        for var in h.format_vars.values():
            var.set(False)
        self.assertEqual(TranscriberApp._formats_phrase(h),
                         "no output files")

    def test_translation_phrase_both_values(self):
        h = _SentenceHarness()
        self.assertEqual(TranscriberApp._translation_phrase(h),
                         "keeping the spoken language")
        h.task_var.set("translate")
        self.assertEqual(TranscriberApp._translation_phrase(h),
                         "translating it to English")

    def test_speakers_phrase_counts_and_automatic(self):
        h = _SentenceHarness()
        self.assertEqual(TranscriberApp._speakers_phrase(h),
                         "speakers counted automatically")
        h.num_speakers_var.set("1")
        self.assertEqual(TranscriberApp._speakers_phrase(h), "1 speaker")
        h.num_speakers_var.set("3")
        self.assertEqual(TranscriberApp._speakers_phrase(h), "3 speakers")

    def test_junk_speaker_count_reads_as_automatic(self):
        h = _SentenceHarness()
        h.num_speakers_var.set("x")
        self.assertEqual(TranscriberApp._speakers_phrase(h),
                         "speakers counted automatically")

    def test_overwrite_phrase_both_values(self):
        h = _SentenceHarness()
        self.assertEqual(TranscriberApp._overwrite_phrase(h),
                         "keep both copies")
        h.overwrite_outputs_var.set(True)
        self.assertEqual(TranscriberApp._overwrite_phrase(h),
                         "replace the old one")


class TestSentenceComposition(unittest.TestCase):
    def test_first_run_sentence_reads_in_full(self):
        h = _SentenceHarness()
        self.assertEqual(
            _sentence_text(TranscriberApp._sentence1_segments(h)),
            "Transcribe as accurately as possible into Text + Subtitles, "
            "keeping the spoken language, with speakers counted "
            "automatically when “Identify speakers” is on.")

    def test_sentence_one_chips_in_reading_order(self):
        h = _SentenceHarness()
        self.assertEqual(
            _chip_keys(TranscriberApp._sentence1_segments(h)),
            ["accuracy", "formats", "translation", "speakers"])

    def test_a_hand_edit_rewords_the_first_phrase(self):
        h = _SentenceHarness()
        h.speed_preset_var.set("custom")
        self.assertTrue(
            _sentence_text(TranscriberApp._sentence1_segments(h)).startswith(
                "Transcribe with custom fine-tune settings into "))

    def test_the_conditional_tail_is_static_text_not_a_chip(self):
        segments = TranscriberApp._sentence1_segments(_SentenceHarness())
        tail_text, tail_chip = segments[-1]
        self.assertEqual(tail_text,
                         " when “Identify speakers” is on.")
        self.assertIsNone(tail_chip)

    def test_second_sentence_reads_in_full_both_ways(self):
        h = _SentenceHarness()
        self.assertEqual(
            _sentence_text(TranscriberApp._sentence2_segments(h)),
            "If a transcript already exists, keep both copies.")
        h.overwrite_outputs_var.set(True)
        self.assertEqual(
            _sentence_text(TranscriberApp._sentence2_segments(h)),
            "If a transcript already exists, replace the old one.")

    def test_second_sentence_chip_is_the_overwrite_choice(self):
        self.assertEqual(
            _chip_keys(TranscriberApp._sentence2_segments(_SentenceHarness())),
            ["overwrite"])


class TestChipMenuTables(unittest.TestCase):
    def test_accuracy_menu_covers_exactly_the_presets(self):
        self.assertCountEqual([key for key, *_ in
                               TranscriberApp._ACCURACY_MENU],
                              list(TranscriberApp.SPEED_PRESETS))

    def test_the_accuracy_menu_reads_from_most_accurate_down(self):
        """The menu opens on the choice most runs should make."""
        self.assertEqual([key for key, *_ in TranscriberApp._ACCURACY_MENU],
                         ["quality", "balanced", "fast"])

    def test_accuracy_menu_labels_are_the_sentence_phrases(self):
        for key, label, _desc, _rec in TranscriberApp._ACCURACY_MENU:
            self.assertEqual(label.lower(),
                             TranscriberApp._PRESET_PHRASES[key])

    def test_the_recommended_accuracy_item_is_the_quality_preset(self):
        recommended = [key for key, _label, _desc, rec
                       in TranscriberApp._ACCURACY_MENU if rec]
        self.assertEqual(recommended, ["quality"])

    def test_formats_menu_covers_exactly_the_output_formats(self):
        self.assertEqual([key for key, *_ in TranscriberApp._FORMATS_MENU],
                         list(OUTPUT_FORMATS))

    def test_translation_menu_recommends_keeping_the_language(self):
        values = [key for key, *_ in TranscriberApp._TRANSLATION_MENU]
        self.assertEqual(values, ["transcribe", "translate"])
        recommended = [key for key, _label, _desc, rec
                       in TranscriberApp._TRANSLATION_MENU if rec]
        self.assertEqual(recommended, ["transcribe"])

    def test_speakers_menu_offers_automatic_plus_one_to_ten(self):
        values = [key for key, *_ in TranscriberApp._SPEAKERS_MENU]
        self.assertEqual(values, ["0"] + [str(n) for n in range(1, 11)])
        recommended = [key for key, _label, _desc, rec
                       in TranscriberApp._SPEAKERS_MENU if rec]
        self.assertEqual(recommended, ["0"])

    def test_overwrite_menu_recommends_keeping_both(self):
        values = [key for key, *_ in TranscriberApp._OVERWRITE_MENU]
        self.assertEqual(values, [False, True])
        recommended = [key for key, _label, _desc, rec
                       in TranscriberApp._OVERWRITE_MENU if rec]
        self.assertEqual(recommended, [False])

    def test_phrase_tables_cover_exactly_the_offered_values(self):
        self.assertEqual(set(TranscriberApp._PRESET_PHRASES),
                         set(TranscriberApp.SPEED_PRESETS) | {"custom"})
        self.assertEqual(set(TranscriberApp._FORMAT_SHORT),
                         set(OUTPUT_FORMATS))

    def test_every_menu_marks_exactly_one_recommended_item(self):
        for table in (TranscriberApp._ACCURACY_MENU,
                      TranscriberApp._TRANSLATION_MENU,
                      TranscriberApp._SPEAKERS_MENU,
                      TranscriberApp._OVERWRITE_MENU):
            self.assertEqual(
                sum(1 for _key, _label, _desc, rec in table if rec), 1)


class TestChipActions(unittest.TestCase):
    def test_choosing_translation_writes_the_task_var(self):
        h = _SentenceHarness()
        TranscriberApp._choose_translation(h, "translate")
        self.assertEqual(h.task_var.get(), "translate")

    def test_choosing_a_speaker_count_writes_the_var(self):
        h = _SentenceHarness()
        TranscriberApp._choose_speakers(h, "4")
        self.assertEqual(h.num_speakers_var.get(), "4")

    def test_choosing_overwrite_writes_the_var_and_saves(self):
        h = _SentenceHarness()
        TranscriberApp._choose_overwrite(h, True)
        self.assertTrue(h.overwrite_outputs_var.get())
        self.assertEqual(h.saved, 1)

    def test_toggling_a_format_flips_only_that_var(self):
        h = _SentenceHarness()
        TranscriberApp._toggle_format(h, "json")
        self.assertTrue(h.format_vars["json"].get())
        self.assertTrue(h.format_vars["txt"].get())
        TranscriberApp._toggle_format(h, "json")
        self.assertFalse(h.format_vars["json"].get())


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
