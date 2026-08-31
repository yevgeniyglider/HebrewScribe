"""The plan card's values are chips, and each chip's menu offers the rest.

The card carries every everyday choice a run makes, so two of its chips
answer two questions at once and their menus are grouped: the language chip
also settles translation, and the folder chip also settles what happens to a
transcript already on disk.
"""

import unittest
from pathlib import Path
from unittest.mock import patch

from hebrewscribe.core.utils import LANGUAGE_OPTIONS, OUTPUT_FORMATS
from hebrewscribe.ui import presenter
from hebrewscribe.ui.app import PLAN_CHIPS, TranscriberApp
from hebrewscribe.ui.format import LANGUAGE_DISPLAY


class _Var:
    def __init__(self, value=""):
        self._value = value

    def get(self):
        return self._value

    def set(self, value):
        self._value = value


class ChipHarness:
    """Every var a chip menu reads, and the actions its rows run."""

    _ACCURACY_MENU = TranscriberApp._ACCURACY_MENU
    _FORMATS_MENU = TranscriberApp._FORMATS_MENU
    _LANGUAGE_MENU = TranscriberApp._LANGUAGE_MENU
    _SPEAKER_LABELS_MENU = TranscriberApp._SPEAKER_LABELS_MENU
    _TRANSLATION_MENU = TranscriberApp._TRANSLATION_MENU
    _OVERWRITE_MENU = TranscriberApp._OVERWRITE_MENU
    SPEED_PRESETS = TranscriberApp.SPEED_PRESETS
    _apply_speed_preset = TranscriberApp._apply_speed_preset
    _select_speed_preset = TranscriberApp._select_speed_preset
    _speakers_within_menu = TranscriberApp._speakers_within_menu
    _chip_menu_rows = TranscriberApp._chip_menu_rows
    _pick_from_menu = TranscriberApp._pick_from_menu
    _run_from_menu = TranscriberApp._run_from_menu
    _choose_language = TranscriberApp._choose_language
    _on_language_display_changed = TranscriberApp._on_language_display_changed
    _choose_speaker_labels = TranscriberApp._choose_speaker_labels
    _choose_translation = TranscriberApp._choose_translation
    _choose_overwrite = TranscriberApp._choose_overwrite
    _toggle_format = TranscriberApp._toggle_format
    _toggle_format_from_menu = TranscriberApp._toggle_format_from_menu
    _open_chip_menu = TranscriberApp._open_chip_menu
    _plan_speakers_value = TranscriberApp._plan_speakers_value
    _SPEAKERS_OFF = TranscriberApp._SPEAKERS_OFF

    def __init__(self, language="he", preset="quality", diarize=False,
                 speakers=0, formats=("txt", "srt"), output_dir=""):
        self.output_dir_var = _Var(output_dir)
        self.language_var = _Var(language)
        self._lang_display_var = _Var(LANGUAGE_DISPLAY.get(language, language))
        self.speed_preset_var = _Var(preset)
        self.diarize_var = _Var(diarize)
        self.num_speakers_var = _Var(str(speakers))
        self.task_var = _Var("transcribe")
        self.overwrite_outputs_var = _Var(False)
        self.format_vars = {f: _Var(f in formats)
                            for f in ("txt", "srt", "json")}
        self.beam_size_var = _Var("5")
        self.vad_var = _Var(True)
        self.condition_on_previous_text_var = _Var(True)
        self.batch_size_var = _Var("0")
        self._chip_menu = None
        self.language_changed = 0
        self.chose_folder = 0
        self.opened_folder = 0
        self.closed = 0
        self.saved = 0

    # -- collaborators the borrowed methods call --------------------------

    def _on_language_changed(self):
        self.language_changed += 1

    def choose_output_dir(self):
        self.chose_folder += 1

    def open_output_folder(self):
        self.opened_folder += 1

    def _close_chip_menu(self):
        self.closed += 1

    def save_config_from_ui(self):
        self.saved += 1

    # -- readers ----------------------------------------------------------

    def rows(self, key):
        """The choosable rows, without the group headings between them."""
        return [spec for spec in self._chip_menu_rows(key)
                if not isinstance(spec, str)]

    def headings(self, key):
        """The group headings, in the order the menu shows them."""
        return [spec for spec in self._chip_menu_rows(key)
                if isinstance(spec, str)]

    def labels(self, key):
        return [label for label, _desc, _rec, _cur, _cmd in self.rows(key)]

    def ticked(self, key):
        return [label for label, _desc, _rec, cur, _cmd in self.rows(key)
                if cur]

    def pick(self, key, label):
        """Run the row that reads *label*, as a click on it would."""
        for row_label, _desc, _rec, _cur, command in self.rows(key):
            if row_label == label:
                command()
                return
        raise AssertionError(f"{key} has no row reading {label!r}")


class TestTheCardCarriesEveryEverydayChoice(unittest.TestCase):
    def test_the_plan_card_names_its_five_chips(self):
        self.assertEqual(list(PLAN_CHIPS),
                         ["Language", "Accuracy", "Speakers", "Save as",
                          "Save to"])

    def test_every_row_of_the_card_has_a_chip(self):
        rows = [label for label, _value
                in TranscriberApp._plan_row_values(_PlanRowHarness())]
        self.assertEqual(list(PLAN_CHIPS), rows)

    def test_every_var_a_run_reads_is_reachable_from_a_chip(self):
        """No everyday choice is left without a chip that writes it: the
        Settings window offers none of them."""
        h = ChipHarness()
        reachable = set()
        for key in PLAN_CHIPS.values():
            reachable.update(label for label, *_ in h.rows(key))
        for label in ("Translate the transcript to English",
                      "Keep both copies", "Replace the old one"):
            self.assertIn(label, reachable)


class _PlanRowHarness:
    """Just enough of the app for _plan_row_values to name its rows."""

    _output_is_beside_audio = TranscriberApp._output_is_beside_audio
    _speakers_within_menu = TranscriberApp._speakers_within_menu

    def __init__(self):
        self.file_paths = []
        self.language_var = _Var("he")
        self.task_var = _Var("transcribe")
        self.speed_preset_var = _Var("quality")
        self.diarize_var = _Var(False)
        self.num_speakers_var = _Var("0")
        self.format_vars = {f: _Var(f == "txt")
                            for f in ("txt", "srt", "json")}
        self.output_dir_var = _Var("")


class TestTheLanguageChip(unittest.TestCase):
    def test_it_offers_every_language_by_its_display_name(self):
        h = ChipHarness()
        self.assertEqual(h.labels("plan_language")[:len(LANGUAGE_OPTIONS)],
                         [LANGUAGE_DISPLAY[c] for c in LANGUAGE_OPTIONS])

    def test_the_current_language_is_the_ticked_row(self):
        h = ChipHarness(language="ru")
        self.assertIn("Russian", h.ticked("plan_language"))

    def test_no_language_carries_a_recommended_badge(self):
        h = ChipHarness()
        badges = [rec for _l, _d, rec, _c, _cmd in h.rows("plan_language")]
        self.assertEqual(badges[:len(LANGUAGE_OPTIONS)],
                         [False] * len(LANGUAGE_OPTIONS))

    def test_picking_one_takes_the_route_the_language_control_takes(self):
        h = ChipHarness(language="he")
        h.pick("plan_language", "French")
        self.assertEqual(h.language_var.get(), "fr")
        self.assertEqual(h._lang_display_var.get(), "French")
        self.assertEqual(h.language_changed, 1)

    def test_picking_one_closes_the_menu_first(self):
        h = ChipHarness()
        h.pick("plan_language", "English")
        self.assertEqual(h.closed, 1)


class TestTheLanguageChipAlsoCarriesTranslation(unittest.TestCase):
    """The language spoken and the language written are one question asked
    twice, so one chip answers both."""

    def test_the_menu_names_its_two_groups(self):
        h = ChipHarness()
        self.assertEqual(h.headings("plan_language"),
                         ["Language of the audio", "The transcript"])

    def test_it_offers_both_translation_choices_after_the_languages(self):
        h = ChipHarness()
        self.assertEqual(h.labels("plan_language")[len(LANGUAGE_OPTIONS):],
                         [label for _v, label, _d, _r
                          in TranscriberApp._TRANSLATION_MENU])

    def test_keeping_the_spoken_language_is_ticked_by_default(self):
        h = ChipHarness()
        self.assertIn("Keep the spoken language", h.ticked("plan_language"))

    def test_picking_translation_writes_the_var_a_run_reads(self):
        h = ChipHarness()
        h.pick("plan_language", "Translate the transcript to English")
        self.assertEqual(h.task_var.get(), "translate")

    def test_picking_it_back_returns_to_the_spoken_language(self):
        h = ChipHarness()
        h.task_var.set("translate")
        h.pick("plan_language", "Keep the spoken language")
        self.assertEqual(h.task_var.get(), "transcribe")

    def test_choosing_a_language_leaves_the_translation_choice_alone(self):
        h = ChipHarness()
        h.task_var.set("translate")
        h.pick("plan_language", "French")
        self.assertEqual(h.task_var.get(), "translate")


class TestTheAccuracyChip(unittest.TestCase):
    def test_its_rows_read_as_the_card_reads(self):
        h = ChipHarness()
        self.assertEqual(
            h.labels("plan_accuracy"),
            [presenter.accuracy_row(v) for v, *_ in
             TranscriberApp._ACCURACY_MENU])

    def test_the_ticked_row_is_the_value_the_chip_shows(self):
        h = ChipHarness(preset="fast")
        self.assertEqual(h.ticked("plan_accuracy"),
                         [presenter.accuracy_row("fast")])

    def test_picking_one_applies_its_preset(self):
        h = ChipHarness(preset="quality")
        h.pick("plan_accuracy", presenter.accuracy_row("fast"))
        self.assertEqual(h.speed_preset_var.get(), "fast")
        self.assertEqual(h.beam_size_var.get(), "1")

    def test_a_hand_edited_preset_ticks_nothing(self):
        h = ChipHarness(preset="custom")
        self.assertEqual(h.ticked("plan_accuracy"), [])


@patch("hebrewscribe.ui.app._HAS_PYANNOTE", True)
class TestTheSpeakersChip(unittest.TestCase):
    """The menu below is the one an installed speaker-identification engine
    earns; the last test states what is offered without one."""

    def test_it_offers_no_labels_then_automatic_then_the_counts(self):
        h = ChipHarness()
        self.assertEqual(
            h.labels("plan_speakers"),
            [presenter.speakers_row(False), presenter.speakers_row(True)]
            + [presenter.speakers_row(True, n) for n in range(1, 11)])

    def test_only_the_first_row_carries_the_recommended_badge(self):
        h = ChipHarness()
        self.assertEqual(
            [rec for _l, _d, rec, _c, _cmd in h.rows("plan_speakers")],
            [True] + [False] * 11)

    def test_the_ticked_row_is_the_value_the_chip_shows(self):
        self.assertEqual(ChipHarness(diarize=False).ticked("plan_speakers"),
                         [presenter.speakers_row(False)])
        self.assertEqual(ChipHarness(diarize=True).ticked("plan_speakers"),
                         [presenter.speakers_row(True)])
        self.assertEqual(
            ChipHarness(diarize=True, speakers=3).ticked("plan_speakers"),
            [presenter.speakers_row(True, 3)])

    def test_a_count_the_menu_does_not_list_ticks_nothing(self):
        self.assertEqual(
            ChipHarness(diarize=True, speakers=12).ticked("plan_speakers"),
            [])

    def test_a_stored_count_is_not_ticked_while_labelling_is_off(self):
        self.assertEqual(
            ChipHarness(diarize=False, speakers=3).ticked("plan_speakers"),
            [presenter.speakers_row(False)])

    def test_picking_automatic_arms_the_toggle_the_run_reads(self):
        h = ChipHarness(diarize=False, speakers=3)
        h.pick("plan_speakers", presenter.speakers_row(True))
        self.assertTrue(h.diarize_var.get())
        self.assertEqual(h.num_speakers_var.get(), "0")

    def test_picking_a_count_arms_the_toggle_and_sets_the_number(self):
        h = ChipHarness(diarize=False)
        h.pick("plan_speakers", presenter.speakers_row(True, 4))
        self.assertTrue(h.diarize_var.get())
        self.assertEqual(h.num_speakers_var.get(), "4")

    def test_picking_no_labels_clears_the_toggle_and_keeps_the_count(self):
        """The count is left where it was: turning labelling back on should
        not lose the number that was chosen for it."""
        h = ChipHarness(diarize=True, speakers=4)
        h.pick("plan_speakers", presenter.speakers_row(False))
        self.assertFalse(h.diarize_var.get())
        self.assertEqual(h.num_speakers_var.get(), "4")

    def test_without_the_engine_it_offers_only_what_can_be_run(self):
        with patch("hebrewscribe.ui.app._HAS_PYANNOTE", False):
            h = ChipHarness()
            self.assertEqual(h.labels("plan_speakers"),
                             [presenter.speakers_row(False)])


class TestTheFormatsChip(unittest.TestCase):
    def test_it_offers_every_output_format(self):
        h = ChipHarness()
        self.assertEqual(h.labels("plan_formats"),
                         [label for _v, label, _d
                          in TranscriberApp._FORMATS_MENU])

    def test_every_chosen_format_is_ticked(self):
        h = ChipHarness(formats=("txt", "json"))
        ticked = h.ticked("plan_formats")
        self.assertEqual(len(ticked), 2)
        self.assertNotIn("Subtitles (.srt)", ticked)

    def test_picking_one_flips_only_that_format(self):
        h = ChipHarness(formats=("txt", "srt"))
        h.pick("plan_formats", "Data file (.json)")
        self.assertTrue(h.format_vars["json"].get())
        self.assertTrue(h.format_vars["txt"].get())


class TestTheSaveToChip(unittest.TestCase):
    """The chip is the way to the output folder: it picks the folder,
    and it opens it."""

    def test_with_no_folder_it_only_offers_to_choose_one(self):
        h = ChipHarness(output_dir="")
        self.assertEqual(h.labels("plan_save_to")[:1], ["Choose a folder…"])

    def test_with_a_folder_it_offers_to_change_or_open_it(self):
        h = ChipHarness(output_dir=str(Path("/work/Transcripts")))
        self.assertEqual(h.labels("plan_save_to")[:2],
                         ["Choose another folder…", "Open this folder"])

    def test_the_open_row_names_where_the_folder_is(self):
        folder = str(Path("/work/Transcripts"))
        h = ChipHarness(output_dir=folder)
        descriptions = [desc for _l, desc, _r, _c, _cmd
                        in h.rows("plan_save_to")]
        self.assertIn(folder, descriptions)

    def test_neither_folder_row_is_ticked(self):
        """They are actions, not a choice between two states."""
        h = ChipHarness(output_dir=str(Path("/work/Transcripts")))
        ticked = h.ticked("plan_save_to")
        self.assertNotIn("Choose another folder…", ticked)
        self.assertNotIn("Open this folder", ticked)

    def test_choosing_a_folder_opens_the_picker(self):
        h = ChipHarness(output_dir="")
        h.pick("plan_save_to", "Choose a folder…")
        self.assertEqual(h.chose_folder, 1)
        self.assertEqual(h.opened_folder, 0)

    def test_opening_it_hands_the_folder_to_the_file_manager(self):
        h = ChipHarness(output_dir=str(Path("/work/Transcripts")))
        h.pick("plan_save_to", "Open this folder")
        self.assertEqual(h.opened_folder, 1)
        self.assertEqual(h.chose_folder, 0)

    def test_a_pick_closes_the_menu_before_the_dialog_opens(self):
        h = ChipHarness(output_dir="")
        h.pick("plan_save_to", "Choose a folder…")
        self.assertEqual(h.closed, 1)


class TestTheSaveToChipAlsoCarriesOverwrite(unittest.TestCase):
    """Where a transcript goes and what it does to one already there are the
    same question, so they are answered under one chip."""

    def test_the_menu_names_its_two_groups(self):
        h = ChipHarness()
        self.assertEqual(h.headings("plan_save_to"),
                         ["Where the transcripts go",
                          "If a transcript is already there"])

    def test_both_answers_follow_the_folder_rows(self):
        h = ChipHarness(output_dir="")
        self.assertEqual(h.labels("plan_save_to")[1:],
                         [label for _v, label, _d, _r
                          in TranscriberApp._OVERWRITE_MENU])

    def test_keeping_both_copies_is_ticked_by_default(self):
        h = ChipHarness()
        self.assertIn("Keep both copies", h.ticked("plan_save_to"))

    def test_picking_replace_writes_the_var_and_saves_it(self):
        h = ChipHarness()
        h.pick("plan_save_to", "Replace the old one")
        self.assertTrue(h.overwrite_outputs_var.get())
        self.assertEqual(h.saved, 1)

    def test_picking_it_back_returns_to_keeping_both(self):
        h = ChipHarness()
        h.overwrite_outputs_var.set(True)
        h.pick("plan_save_to", "Keep both copies")
        self.assertFalse(h.overwrite_outputs_var.get())


class TestTheMenuTables(unittest.TestCase):
    """What each table offers, and which row it recommends."""

    def test_accuracy_covers_exactly_the_presets(self):
        self.assertCountEqual([key for key, *_ in
                               TranscriberApp._ACCURACY_MENU],
                              list(TranscriberApp.SPEED_PRESETS))

    def test_the_accuracy_menu_reads_from_most_accurate_down(self):
        """The menu opens on the choice most runs should make."""
        self.assertEqual([key for key, *_ in TranscriberApp._ACCURACY_MENU],
                         ["quality", "balanced", "fast"])

    def test_accuracy_carries_no_label_of_its_own(self):
        """Its rows read as the card's Accuracy row reads, so there is only
        one wording of each choice to keep true."""
        for row in TranscriberApp._ACCURACY_MENU:
            self.assertEqual(len(row), 3)

    def test_the_recommended_accuracy_item_is_the_quality_preset(self):
        recommended = [key for key, _desc, rec
                       in TranscriberApp._ACCURACY_MENU if rec]
        self.assertEqual(recommended, ["quality"])

    def test_formats_covers_exactly_the_output_formats(self):
        self.assertEqual([key for key, *_ in TranscriberApp._FORMATS_MENU],
                         list(OUTPUT_FORMATS))

    def test_translation_recommends_keeping_the_language(self):
        values = [key for key, *_ in TranscriberApp._TRANSLATION_MENU]
        self.assertEqual(values, ["transcribe", "translate"])
        recommended = [key for key, _label, _desc, rec
                       in TranscriberApp._TRANSLATION_MENU if rec]
        self.assertEqual(recommended, ["transcribe"])

    def test_overwrite_recommends_keeping_both(self):
        values = [key for key, *_ in TranscriberApp._OVERWRITE_MENU]
        self.assertEqual(values, [False, True])
        recommended = [key for key, _label, _desc, rec
                       in TranscriberApp._OVERWRITE_MENU if rec]
        self.assertEqual(recommended, [False])

    def test_every_menu_marks_exactly_one_recommended_item(self):
        for table in (TranscriberApp._TRANSLATION_MENU,
                      TranscriberApp._OVERWRITE_MENU):
            self.assertEqual(
                sum(1 for _key, _label, _desc, rec in table if rec), 1)
        self.assertEqual(
            sum(1 for _key, _desc, rec in TranscriberApp._ACCURACY_MENU
                if rec), 1)


class TestAKeyWithNoTable(unittest.TestCase):
    def test_an_unknown_key_offers_nothing(self):
        self.assertEqual(ChipHarness().rows("nonsense"), [])

    def test_a_key_the_window_used_to_carry_offers_nothing(self):
        """Every everyday choice is on the card now, so the keys the
        Settings window's own chips answered to are gone."""
        h = ChipHarness()
        for key in ("accuracy", "formats", "translation", "speakers",
                    "overwrite"):
            self.assertEqual(h.rows(key), [], key)


class _Anchor:
    def __init__(self, owner):
        self._owner = owner

    def winfo_toplevel(self):
        return self._owner


class _MenuHarness(ChipHarness):
    """Opens a chip menu without building one."""

    _new_chip_menu = TranscriberApp._new_chip_menu

    def __init__(self, locked=False, recording=False):
        super().__init__()
        self._run_locked = locked
        self._recording_locked = recording
        self._chip_widgets = {}
        self.built = []

    def _build_chip_menu(self, key, anchor):
        self.built.append(key)


class TestOpeningAChipMenu(unittest.TestCase):
    def test_the_popup_belongs_to_the_window_its_chip_is_in(self):
        h = _MenuHarness()
        window = object()
        with patch("hebrewscribe.ui.app.tk.Toplevel") as toplevel:
            h._new_chip_menu(_Anchor(window))
        toplevel.assert_called_once_with(window)

    def test_a_chip_with_no_widget_opens_nothing(self):
        h = _MenuHarness()
        h._open_chip_menu("plan_accuracy")
        self.assertEqual(h.built, [])

    def test_a_plan_chip_opens_when_no_run_holds_the_settings(self):
        h = _MenuHarness(locked=False)
        h._chip_widgets["plan_accuracy"] = _Anchor(object())
        h._open_chip_menu("plan_accuracy")
        self.assertEqual(h.built, ["plan_accuracy"])

    def test_a_run_freezes_every_chip(self):
        """A run has these settings in hand, so none of the card's chips
        accepts an edit until it finishes."""
        for key in PLAN_CHIPS.values():
            h = _MenuHarness(locked=True)
            h._chip_widgets[key] = _Anchor(object())
            h._open_chip_menu(key)
            self.assertEqual(h.built, [], f"{key} opened during a run")

    def test_dictation_holds_the_speakers_chip(self):
        """Dictation clears "Identify speakers" and puts it back when it
        ends, so the chip must not write over what it is holding."""
        h = _MenuHarness(recording=True)
        h._chip_widgets["plan_speakers"] = _Anchor(object())
        h._open_chip_menu("plan_speakers")
        self.assertEqual(h.built, [])

    def test_dictation_leaves_the_other_chips_alone(self):
        h = _MenuHarness(recording=True)
        h._chip_widgets["plan_accuracy"] = _Anchor(object())
        h._open_chip_menu("plan_accuracy")
        self.assertEqual(h.built, ["plan_accuracy"])

    def test_opening_one_dismisses_the_menu_already_open(self):
        h = _MenuHarness()
        h._chip_widgets["plan_accuracy"] = _Anchor(object())
        h._open_chip_menu("plan_accuracy")
        self.assertEqual(h.closed, 1)


if __name__ == "__main__":
    unittest.main()
