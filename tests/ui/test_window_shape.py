"""What the window is built from, once every control sits where it belongs.

A removed control has to be gone from the source, not merely unpacked: an
attribute nobody sets is still read by whatever kept a reference to it, and
the window cannot build twice under a headless stub. So these read the
module the way a reviewer would — every ``self.<name>`` it mentions — and
name what must no longer appear.
"""

import ast
import unittest
from pathlib import Path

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
    """Start, Pause, Stop and Cancel live in the pane that owns them, so
    the bar that used to carry them has nothing left to hold."""

    def setUp(self):
        self.attrs = _self_attributes()

    def test_open_output_folder_is_no_longer_a_button(self):
        self.assertTrue("_open_out_btn" not in self.attrs,
                        "the per-row Show, the result card and the "
                        "\"Save to\" chip all reach the folder")

    def test_the_post_run_controls_are_gone(self):
        for gone in ("_done_controls", "_retry_btn"):
            self.assertTrue(gone not in self.attrs,
                            f"{gone} outlived the action bar")

    def test_nothing_shows_or_hides_them_any_more(self):
        for gone in ("_show_done_controls", "_hide_done_controls"):
            self.assertFalse(hasattr(TranscriberApp, gone),
                             f"{gone} outlived the action bar")

    def test_retrying_a_failed_file_is_still_offered(self):
        """The amber strip names the file and offers the retry beside it."""
        self.assertIn("_retry_link", self.attrs)
        self.assertTrue(hasattr(TranscriberApp, "_retry_failed"))

    def test_the_folder_can_still_be_opened(self):
        self.assertTrue(hasattr(TranscriberApp, "open_output_folder"))


if __name__ == "__main__":
    unittest.main()
