"""What the window is built from, once every control sits where it belongs.

A removed control has to be gone from the source, not merely unpacked: an
attribute nobody sets is still read by whatever kept a reference to it, and
the window cannot build twice under a headless stub. So these read the
module the way a reviewer would — every ``self.<name>`` it mentions — and
name what must not appear.
"""

import ast
import unittest
from pathlib import Path
from unittest.mock import patch

from hebrewscribe.ui import app as app_mod
from hebrewscribe.ui.app import TranscriberApp


def _self_attributes() -> set:
    """Every attribute name the module reads or writes on ``self``."""
    tree = ast.parse(Path(app_mod.__file__).read_text(encoding="utf-8"))
    return {node.attr for node in ast.walk(tree)
            if isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "self"}


class TestTheBottomActionBarIsGone(unittest.TestCase):
    """Start, Pause, Stop and Cancel live in the pane that owns them;
    the window has no bottom action bar."""

    def setUp(self):
        self.attrs = _self_attributes()

    def test_open_output_folder_is_not_a_button(self):
        self.assertTrue("_open_out_btn" not in self.attrs,
                        "the per-row Show, the result card and the "
                        "\"Save to\" chip all reach the folder")

    def test_the_post_run_controls_are_gone(self):
        for gone in ("_done_controls", "_retry_btn"):
            self.assertTrue(gone not in self.attrs,
                            f"{gone} is still referenced in the module")

    def test_nothing_shows_or_hides_them(self):
        for gone in ("_show_done_controls", "_hide_done_controls"):
            self.assertFalse(hasattr(TranscriberApp, gone),
                             f"{gone} is still referenced in the module")

    def test_retrying_a_failed_file_is_offered(self):
        """The amber strip names the file and offers the retry beside it."""
        self.assertIn("_retry_link", self.attrs)
        self.assertTrue(hasattr(TranscriberApp, "_retry_failed"))

    def test_the_folder_can_be_opened(self):
        self.assertTrue(hasattr(TranscriberApp, "open_output_folder"))


class TestTheTextPanelHasNoTabs(unittest.TestCase):
    """One panel, holding the transcript. What went wrong is offered on the
    row it happened to, and the run writes its own log to disk."""

    def setUp(self):
        self.attrs = _self_attributes()

    def test_the_tabs_are_gone(self):
        self.assertTrue("_detail_notebook" not in self.attrs,
                        "the panel holds the transcript and nothing else")

    def test_the_log_view_is_gone(self):
        for gone in ("_activity_tree", "_activity_menu", "log_text",
                     "_log_raw_frame", "_log_activity_frame",
                     "_log_raw_btn", "_log_activity_btn",
                     "_activity_log_view", "_log_entries"):
            self.assertTrue(gone not in self.attrs,
                            f"{gone} is still referenced in the module")

    def test_no_method_switches_between_log_views(self):
        for gone in ("_switch_log_view", "_record_log", "_activity_insert",
                     "_activity_begin_run", "_activity_expand_all"):
            self.assertFalse(hasattr(TranscriberApp, gone),
                             f"{gone} is still referenced in the module")

    def test_the_transcript_panel_stays(self):
        self.assertIn("preview_text", self.attrs)

    def test_a_file_that_did_not_work_says_why(self):
        self.assertTrue(hasattr(TranscriberApp, "_show_file_error"))


class TestTheWindowFoot(unittest.TestCase):
    """A thin row under everything: the way into the settings on the left,
    what this is and which version on the right."""

    def setUp(self):
        self.attrs = _self_attributes()

    def test_the_foot_offers_every_setting(self):
        self.assertIn("_all_settings_link", self.attrs)

    def test_the_foot_names_the_app_and_its_version(self):
        self.assertIn("_version_link", self.attrs)

    def test_keep_awake_is_a_setting(self):
        """The dialog owns the toggle; the window keeps the variable it
        reads."""
        self.assertIn("_keep_awake_check", self.attrs)
        self.assertIn("prevent_sleep_var", self.attrs)

    def test_the_device_line_is_written(self):
        self.assertIn("device_info_var", self.attrs)
        self.assertTrue(hasattr(TranscriberApp, "_detect_device_info"))


class TestTheToolbarIsWhatActsOnTheQueue(unittest.TestCase):
    """Add files, Add folder, Remove, Clear session — and Record at the end
    when the setting that offers it is on. Reordering is a drag, so the
    toolbar carries no move arrows."""

    def setUp(self):
        self.attrs = _self_attributes()

    def test_the_four_move_buttons_are_gone(self):
        for gone in ("_btn_move_top", "_btn_move_up", "_btn_move_down",
                     "_btn_move_bottom"):
            self.assertTrue(gone not in self.attrs,
                            f"{gone} is still referenced in the module")

    def test_what_can_move_is_worked_out(self):
        """The context menu offers every direction a selection can move."""
        self.assertIn("_move_capability", self.attrs)
        self.assertTrue(hasattr(TranscriberApp, "_update_move_button_state"))

    def test_every_way_of_moving_a_row_survives(self):
        for kept in ("_move_selection_top", "_move_selection_up",
                     "_move_selection_down", "_move_selection_bottom"):
            self.assertTrue(hasattr(TranscriberApp, kept),
                            f"{kept} is what Alt+arrow and the menu call")

    def test_alt_and_an_arrow_moves_a_row(self):
        """It is the one route that is not a mouse gesture, so the four
        accelerators must be bound."""
        source = Path(app_mod.__file__).read_text(encoding="utf-8")
        for sequence in ("<Alt-Home>", "<Alt-Up>", "<Alt-Down>",
                         "<Alt-End>"):
            self.assertIn(f'self.bind("{sequence}"', source,
                          f"{sequence} is not bound")


class _LogHarness:
    """The app, reduced to the one method that narrates a run."""

    log = TranscriberApp.log


class TestTheRunIsNarratedToTheLogFile(unittest.TestCase):
    """With no Log tab, the rotating file log is where a run's account of
    itself goes — and the level it goes at still reads only the head of the
    message, so a file name can never colour a line."""

    def _level(self, message, level="info"):
        with patch.object(app_mod, "logger") as recorded:
            _LogHarness().log(message, level=level)
        calls = [name for name in ("info", "warning", "error")
                 if getattr(recorded, name).called]
        self.assertEqual(len(calls), 1, f"wrote {calls}")
        getattr(recorded, calls[0]).assert_called_once()
        return calls[0]

    def test_an_ordinary_line_is_information(self):
        self.assertEqual(self._level("Added 3 files."), "info")

    def test_an_error_head_is_an_error(self):
        self.assertEqual(self._level("ERROR in a.mp3: boom"), "error")

    def test_a_failure_is_an_error(self):
        self.assertEqual(self._level("Transcription failed: something broke"),
                         "error")

    def test_a_traceback_is_an_error(self):
        self.assertEqual(self._level("Traceback (most recent call last):"),
                         "error")

    def test_a_warning_head_is_a_warning(self):
        self.assertEqual(self._level("Warning: ffmpeg not found"), "warning")

    def test_a_file_named_after_the_colon_cannot_raise_the_level(self):
        self.assertEqual(self._level("Transcribing: error_analysis.wav"),
                         "info")
        self.assertEqual(self._level("Done: interview_failed_mic.mp3"),
                         "info")

    def test_a_quoted_name_carrying_a_colon_cannot_either(self):
        self.assertEqual(self._level(
            "Output renamed to 'failed interview: part 2.*' to avoid "
            "collision"), "info")

    def test_an_explicit_level_is_kept(self):
        self.assertEqual(self._level("Transcribing: x.wav", level="error"),
                         "error")
        self.assertEqual(self._level("speaker labels lost", level="warning"),
                         "warning")



class TestTheSplitIsTheUsers(unittest.TestCase):
    """The window positions the sash once, at launch. Nothing afterwards
    moves it but the user — and dictation, which puts it back."""

    def test_no_state_transition_reaches_the_sash(self):
        """Progress events arrive every 120 ms; a state transition that
        touched the sash would pull a dragged divider back before the
        user lets go."""
        import inspect
        from hebrewscribe.ui.app import TranscriberApp
        source = inspect.getsource(TranscriberApp._apply_app_state)
        for reach in ("sashpos", "_set_panel_ratio", "_apply_panel_ratio"):
            self.assertNotIn(reach, source,
                             f"_apply_app_state moves the sash via {reach}")

    def test_the_only_positioner_is_the_one_shot(self):
        import inspect
        from hebrewscribe.ui import app as app_module
        source = inspect.getsource(app_module)
        callers = [line.strip() for line in source.splitlines()
                   if "_set_panel_ratio(" in line and "def " not in line]
        self.assertEqual(
            len(callers), 2,
            f"_set_panel_ratio has gained a caller: {callers}")


class TestTheDictationControlsKeepTheirRoom(unittest.TestCase):
    """Copy, Clear and Save to file are the only way a spoken transcript is
    kept, and the quit prompt warns that closing loses it. Their row is
    packed against the bottom of the panel and packed before the transcript
    box, so its height is taken out of the cavity first. The box asks for
    more height than the panel is ever given, and pack hands a row that
    comes after it nothing at all — at which point the transcript is on
    screen with no way to keep it."""

    def setUp(self):
        import inspect
        from hebrewscribe.ui.app import TranscriberApp
        self.source = inspect.getsource(TranscriberApp._build_ui)

    def _pack_line(self, needle):
        for line in self.source.splitlines():
            if needle in line and ".pack(" in line:
                return line.strip()
        self.fail(f"no pack call found for {needle}")

    def test_the_row_is_packed_against_the_bottom(self):
        self.assertIn('side="bottom"', self._pack_line("rec_toolbar"))

    def test_the_row_is_packed_before_the_transcript_box(self):
        lines = self.source.splitlines()
        toolbar = next(i for i, line in enumerate(lines)
                       if "rec_toolbar.pack(" in line)
        box = next(i for i, line in enumerate(lines)
                   if "rec_text_frame.pack(" in line)
        self.assertLess(toolbar, box,
                        "the transcript box claims the cavity first and the "
                        "row of controls is handed nothing")


class TestBothTranscriptBarsAnswerToTheirText(unittest.TestCase):
    """A transcript's scrollbar reaches the screen through the show-on-overflow
    rule and through nothing else. Handed Tk's plain ``set`` instead, or packed
    once while the window is built, it is back to being squeezed out by a box
    that asks for more width than its pane has — and every test of the rule
    itself goes on passing, because the rule is no longer what the pane calls.
    So these read the wiring rather than the rule."""

    def setUp(self):
        import ast
        import inspect
        import textwrap
        from hebrewscribe.ui.app import TranscriberApp
        self.ast = ast
        self.tree = ast.parse(textwrap.dedent(
            inspect.getsource(TranscriberApp._build_ui)))

    def _wired_pairs(self):
        """The (bar, box) pair of every call to the show-on-overflow rule."""
        ast = self.ast
        pairs = set()
        for node in ast.walk(self.tree):
            if (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "sync_transcript_scrollbar"
                    and len(node.args) >= 2):
                pairs.add(tuple(
                    arg.attr if isinstance(arg, ast.Attribute) else "?"
                    for arg in node.args[:2]))
        return pairs

    def _bars_given_a_geometry_manager(self):
        ast = self.ast
        placed = set()
        for node in ast.walk(self.tree):
            if (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr in ("pack", "grid", "place")
                    and isinstance(node.func.value, ast.Attribute)
                    and node.func.value.attr in ("_rec_vsb", "_preview_vsb")):
                placed.add(node.func.value.attr)
        return placed

    def test_the_live_transcript_is_wired_to_the_rule(self):
        self.assertIn(("_rec_vsb", "_rec_text"), self._wired_pairs())

    def test_the_batch_preview_is_wired_to_the_rule(self):
        self.assertIn(("_preview_vsb", "preview_text"), self._wired_pairs())

    def test_neither_bar_is_put_on_screen_while_the_window_is_built(self):
        self.assertEqual(self._bars_given_a_geometry_manager(), set())


if __name__ == "__main__":
    unittest.main()
