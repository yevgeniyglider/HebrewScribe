"""The About dialog: where it leads, and when it offers a Store rating."""

import ast
import sys
import unittest
from pathlib import Path
from unittest import mock

from hebrewscribe.ui.app import TranscriberApp

_APP_SOURCE = (Path(__file__).resolve().parent.parent.parent
               / "hebrewscribe" / "ui" / "app.py")


class TestTheStoreRatingIsOfferedOnlyWherePackaged(unittest.TestCase):
    """The Store lists the packaged Windows build; nothing else can be
    rated there."""

    def _available(self, platform, frozen):
        with mock.patch.object(sys, "platform", platform):
            if frozen:
                with mock.patch.object(sys, "frozen", True, create=True):
                    return TranscriberApp._store_review_available()
            with mock.patch.dict(sys.__dict__):
                sys.__dict__.pop("frozen", None)
                return TranscriberApp._store_review_available()

    def test_a_packaged_windows_run_can_rate(self):
        self.assertTrue(self._available("win32", frozen=True))

    def test_a_source_run_on_windows_cannot(self):
        self.assertFalse(self._available("win32", frozen=False))

    def test_a_packaged_mac_run_cannot(self):
        self.assertFalse(self._available("darwin", frozen=True))

    def test_the_review_address_names_the_store_listing(self):
        self.assertEqual(
            TranscriberApp._STORE_REVIEW,
            "ms-windows-store://review/?ProductId=9PBS32VWZPBB")


class TestADocumentOpensFromTheBundleOrOnline(unittest.TestCase):
    """A licence shipped beside the program opens from there; a checkout
    that lacks the file goes to the published copy."""

    def test_a_bundled_file_opens_locally(self):
        with mock.patch("hebrewscribe.ui.app.os.path.isfile",
                        return_value=True), \
             mock.patch("hebrewscribe.ui.app._open_path") as opened, \
             mock.patch("hebrewscribe.ui.app.webbrowser.open") as browsed:
            TranscriberApp._open_bundled_or_online("LICENSE", "https://x")
        self.assertEqual(opened.call_count, 1)
        self.assertTrue(opened.call_args[0][0].endswith("LICENSE"))
        browsed.assert_not_called()

    def test_a_missing_file_opens_its_online_copy(self):
        with mock.patch("hebrewscribe.ui.app.os.path.isfile",
                        return_value=False), \
             mock.patch("hebrewscribe.ui.app._open_path") as opened, \
             mock.patch("hebrewscribe.ui.app.webbrowser.open") as browsed:
            TranscriberApp._open_bundled_or_online("LICENSE", "https://x")
        opened.assert_not_called()
        browsed.assert_called_once_with("https://x")


class TestTheDestinationsAreTheProjectsOwn(unittest.TestCase):

    def test_the_two_pages_and_the_repository(self):
        self.assertEqual(TranscriberApp._ABOUT_WEBSITE,
                         "https://yevgeniyglider.com/hebrewscribe/")
        self.assertEqual(TranscriberApp._ABOUT_WEBSITE_HE,
                         "https://yevgeniyglider.com/he/hebrewscribe/")
        self.assertEqual(TranscriberApp._ABOUT_REPOSITORY,
                         "https://github.com/yevgeniyglider/HebrewScribe")

    def test_the_store_listing(self):
        self.assertEqual(TranscriberApp._STORE_LISTING,
                         "https://apps.microsoft.com/detail/9PBS32VWZPBB")


class TestTheDialogsWordingMakesNoClaimItCannotKeep(unittest.TestCase):
    """The dialog offers; it never counts, nags, or suggests that content
    leaves the computer."""

    def setUp(self):
        tree = ast.parse(_APP_SOURCE.read_text(encoding="utf-8"))
        self.strings = []
        for node in ast.walk(tree):
            if (isinstance(node, ast.FunctionDef)
                    and node.name in ("_show_about_dialog", "_about_tile",
                                      "_about_nameplate")):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Constant) \
                            and isinstance(sub.value, str):
                        self.strings.append(sub.value)
        self.assertTrue(self.strings)

    def test_the_word_share_appears_nowhere(self):
        for text in self.strings:
            self.assertNotIn("share", text.lower())

    def test_the_offers_are_worded_as_offers(self):
        joined = " ".join(self.strings)
        self.assertIn("Microsoft Store", joined)
        self.assertIn("Rate on the Microsoft Store", joined)
        for pushy in ("please", "enjoying", "love", "!"):
            self.assertNotIn(pushy, joined.lower())


if __name__ == "__main__":
    unittest.main()
