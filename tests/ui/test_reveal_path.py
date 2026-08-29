"""Showing a file in the desktop's own file manager.

Every platform opens a window on the containing folder; where the file
manager can highlight the file it is asked to, and where it cannot the
folder alone is the answer.
"""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from hebrewscribe.ui.format import reveal_path


class TestRevealPath(unittest.TestCase):
    def _reveal(self, platform, target=Path("/audio/out/talk.txt")):
        """Reveal *target* as if it were on disk, on *platform*."""
        with patch.object(sys, "platform", platform), \
             patch("hebrewscribe.ui.format.Path.exists", return_value=True), \
             patch("hebrewscribe.ui.format.subprocess.Popen") as popen, \
             patch("hebrewscribe.ui.format.os.startfile", create=True) as start:
            reveal_path(target)
        return popen, start

    def test_windows_selects_the_file_in_explorer(self):
        target = Path(r"C:\audio\out\talk.txt")
        popen, start = self._reveal("win32", target)
        start.assert_not_called()
        args = popen.call_args[0][0]
        self.assertEqual(args[0], "explorer")
        self.assertEqual(args[1], f"/select,{target}")

    def test_macos_reveals_the_file_in_finder(self):
        target = Path("/audio/out/talk.txt")
        popen, _ = self._reveal("darwin", target)
        self.assertEqual(popen.call_args[0][0], ["open", "-R", str(target)])

    def test_elsewhere_the_folder_is_opened(self):
        target = Path("/audio/out/talk.txt")
        popen, _ = self._reveal("linux", target)
        self.assertEqual(popen.call_args[0][0],
                         ["xdg-open", str(target.parent)])

    def test_a_missing_file_falls_back_to_its_folder(self, ):
        # A transcript deleted since the run still has a folder worth opening.
        target = Path("/audio/out/gone.txt")
        with patch.object(sys, "platform", "darwin"), \
             patch("hebrewscribe.ui.format.Path.exists", return_value=False), \
             patch("hebrewscribe.ui.format.subprocess.Popen") as popen:
            reveal_path(target)
        self.assertEqual(popen.call_args[0][0], ["open", str(target.parent)])


if __name__ == "__main__":
    unittest.main()
