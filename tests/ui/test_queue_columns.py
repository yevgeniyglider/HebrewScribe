"""The queue's columns: File, Length, Status, Transcript.

File is the tree column (``#0``), which is what lets a row carry a file-type
icon beside its name. The other three are value cells, and each is derived
from the state that owns it — the probed duration, the queue's status code,
and what the file's transcripts offer — so a rebuild and an in-place update
always agree.
"""

import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

from hebrewscribe.core.session import DONE, FAILED, QUEUED, RUNNING
from hebrewscribe.core.utils import AUDIO_EXTENSIONS, VIDEO_EXTENSIONS
from hebrewscribe.ui import presenter
from hebrewscribe.ui.format import file_kind
from hebrewscribe.ui.app import (
    QUEUE_COLUMNS, QUEUE_COLUMN_BUDGET_PX, TRANSCRIPT_COLUMN, TranscriberApp,
)
from tests.helpers import install_file_queue, install_row_images
from tests.ui.test_app_reorder import MockTreeview


@dataclass
class _Click:
    """The two fields a Treeview click handler reads off an event."""
    x: int
    y: int


class ColumnHarness:
    """The parts of TranscriberApp that draw a queue row."""

    _status_tag = staticmethod(TranscriberApp._status_tag)
    _is_queued = TranscriberApp._is_queued
    _row_image = TranscriberApp._row_image
    _row_cells = TranscriberApp._row_cells
    _shown_status = TranscriberApp._shown_status
    _transcript_cell = TranscriberApp._transcript_cell
    _on_tree_click = TranscriberApp._on_tree_click
    _path_for_item = TranscriberApp._path_for_item
    _show_transcripts = TranscriberApp._show_transcripts
    _hand_to_file_manager = TranscriberApp._hand_to_file_manager
    _open_transcript = TranscriberApp._open_transcript
    _update_copy_link = TranscriberApp._update_copy_link
    set_tree_row = TranscriberApp.set_tree_row
    _row_tags = TranscriberApp._row_tags
    refresh_file_tree = TranscriberApp.refresh_file_tree

    def __init__(self, paths, statuses=None, durations=None, outputs=None):
        install_file_queue(self, paths, statuses or {})
        self.file_items = {}
        self.file_tree = MockTreeview()
        self.file_durations = dict(durations or {})
        self.file_outputs = dict(outputs or {})
        self.file_errors = {}
        self.errors_shown = []
        self._reading_path = None
        self.file_previews = {}
        install_row_images(self)
        self.refresh_file_tree()

    def _show_file_error(self, path_str):
        self.errors_shown.append(path_str)

    def click(self, path, column):
        """Click *path*'s row in *column* ("#0", "#1", …)."""
        row = list(self.file_paths).index(path)
        self._on_tree_click(_Click(
            x=int(column[1:]) * MockTreeview.COLUMN_WIDTH,
            y=row * MockTreeview.ROW_HEIGHT))

    def cells(self, path):
        return self.file_tree.item(self.file_items[path], "values")

    def tags(self, path):
        return self.file_tree.item(self.file_items[path], "tags")

    def name_cell(self, path):
        return self.file_tree.item(self.file_items[path], "text")

    # -- collaborators the borrowed methods call --------------------------

    def _tree_file_display(self, name):
        return name

    def _update_empty_state(self):
        pass

    def sync_queue_bars(self):
        pass


class TestTheColumnSet(unittest.TestCase):
    def test_the_four_columns(self):
        self.assertEqual(list(QUEUE_COLUMNS), ["#0", "length", "status",
                                               "transcript"])

    def test_the_fixed_columns_leave_the_file_column_its_minimum(self):
        fixed = sum(width for key, (width, _min) in QUEUE_COLUMNS.items()
                    if key != "#0")
        floor = QUEUE_COLUMNS["#0"][1]
        self.assertLessEqual(
            fixed + floor, QUEUE_COLUMN_BUDGET_PX,
            "the queue row must fit the narrowest panel the app allows")

    def test_the_settled_widths(self):
        self.assertEqual(QUEUE_COLUMNS["length"][0], 80)
        # Wide enough for its longest word, "Identifying speakers".
        self.assertEqual(QUEUE_COLUMNS["status"][0], 145)
        # Wide enough for its longest offer, "Show in folder".
        self.assertEqual(QUEUE_COLUMNS["transcript"][0], 100)


class TestTheMarkBesideAName(unittest.TestCase):
    """Every row shows what kind of file it holds, read off the extension."""

    def test_a_video_container_is_marked_as_video(self):
        for name in ("board_meeting.mp4", "lecture.MOV", "clip.webm",
                     "tape.avi", "reel.mkv"):
            self.assertEqual(file_kind(name), "video", name)

    def test_a_sound_file_is_marked_as_audio(self):
        for name in ("voice_memo.wav", "interview_2026.m4a", "talk.mp3",
                     "podcast.ogg", "note.opus"):
            self.assertEqual(file_kind(name), "audio", name)

    def test_an_unfamiliar_name_is_marked_as_audio(self):
        self.assertEqual(file_kind("recording"), "audio")

    def test_every_video_extension_is_one_the_queue_accepts(self):
        self.assertTrue(VIDEO_EXTENSIONS <= AUDIO_EXTENSIONS,
                        "the queue cannot mark a file it will not take")


class TestARowIsDrawnFromItsOwnState(unittest.TestCase):
    def test_the_name_goes_in_the_tree_column(self):
        h = ColumnHarness(["/audio/talk.mp3"])
        self.assertEqual(h.name_cell("/audio/talk.mp3"), "talk.mp3")

    def test_the_three_value_cells(self):
        h = ColumnHarness(["a.wav"], statuses={"a.wav": QUEUED},
                          durations={"a.wav": 90.0})
        self.assertEqual(h.cells("a.wav"),
                         ("01:30", presenter.status_text(QUEUED), ""))

    def test_a_length_arrives_without_touching_the_other_cells(self):
        h = ColumnHarness(["a.wav"], statuses={"a.wav": RUNNING})
        # A file whose duration has not been probed yet shows the placeholder.
        self.assertEqual(h.cells("a.wav")[0], "--:--")
        h.file_durations["a.wav"] = 125.0
        h.set_tree_row("a.wav")
        self.assertEqual(h.cells("a.wav"),
                         ("02:05", presenter.status_text(RUNNING), ""))

    def test_an_update_and_a_rebuild_agree(self):
        h = ColumnHarness(["a.wav", "b.wav"], durations={"a.wav": 60.0})
        h.set_tree_row("a.wav", status=DONE)
        updated = h.cells("a.wav")
        h.refresh_file_tree()
        self.assertEqual(h.cells("a.wav"), updated)

    def test_a_failed_row_is_tagged_for_its_colour(self):
        h = ColumnHarness(["a.wav"])
        h.set_tree_row("a.wav", status=FAILED)
        self.assertIn("failed",
                      h.file_tree.item(h.file_items["a.wav"], "tags"))

    def test_every_second_row_is_striped(self):
        h = ColumnHarness(["a.wav", "b.wav", "c.wav"])
        tags = [h.file_tree.item(h.file_items[p], "tags")
                for p in ("a.wav", "b.wav", "c.wav")]
        self.assertNotIn("stripe", tags[0])
        self.assertIn("stripe", tags[1])
        self.assertNotIn("stripe", tags[2])


class TestARowKeepsWhatItsPositionGivesIt(unittest.TestCase):
    """A row's colour comes from its status, its background from where it
    sits in the list, and its highlight from the pointer. A redraw asks
    for all three: the lengths arrive file by file after a folder is
    added, and each one redraws its row."""

    ROWS = ["/a/1.mp3", "/a/2.mp3", "/a/3.mp3", "/a/4.mp3"]

    def test_every_other_row_is_striped_when_the_list_is_built(self):
        h = ColumnHarness(self.ROWS)
        self.assertEqual([("stripe" in h.tags(p)) for p in self.ROWS],
                         [False, True, False, True])

    def test_a_redraw_keeps_the_stripe(self):
        h = ColumnHarness(self.ROWS)
        for path in self.ROWS:
            h.set_tree_row(path)
        self.assertEqual([("stripe" in h.tags(p)) for p in self.ROWS],
                         [False, True, False, True])

    def test_a_redraw_keeps_the_row_under_the_pointer_highlighted(self):
        h = ColumnHarness(self.ROWS)
        item = h.file_items[self.ROWS[0]]
        h.file_tree.item(item, tags=h.tags(self.ROWS[0]) + ("hover",))
        h.set_tree_row(self.ROWS[0])
        self.assertIn("hover", h.tags(self.ROWS[0]))

    def test_a_redraw_keeps_a_row_that_is_still_flashing(self):
        h = ColumnHarness(self.ROWS)
        item = h.file_items[self.ROWS[1]]
        h.file_tree.item(item, tags=h.tags(self.ROWS[1]) + ("flash",))
        h.set_tree_row(self.ROWS[1])
        self.assertIn("flash", h.tags(self.ROWS[1]))

    def test_the_status_still_colours_the_row(self):
        h = ColumnHarness(self.ROWS)
        h.set_tree_row(self.ROWS[1], status=DONE)
        self.assertIn(DONE, h.tags(self.ROWS[1]))
        self.assertIn("stripe", h.tags(self.ROWS[1]))


class TestTheTranscriptColumn(unittest.TestCase):
    """A finished file offers the way to its transcripts on disk."""

    def _done(self, outputs=("/out/a.txt", "/out/a.srt")):
        return ColumnHarness(["a.wav"], statuses={"a.wav": DONE},
                             outputs={"a.wav": list(outputs)})

    def test_a_finished_row_offers_show(self):
        self.assertEqual(self._done().cells("a.wav")[2],
                         presenter.transcript_action(DONE, has_outputs=True))

    def test_a_waiting_row_offers_nothing(self):
        h = ColumnHarness(["a.wav"], statuses={"a.wav": QUEUED})
        self.assertEqual(h.cells("a.wav")[2], "")

    def test_a_finished_row_with_nothing_written_offers_nothing(self):
        h = ColumnHarness(["a.wav"], statuses={"a.wav": DONE})
        self.assertEqual(h.cells("a.wav")[2], "")

    def test_clicking_it_reveals_the_first_transcript(self):
        h = self._done()
        with patch("hebrewscribe.ui.app.reveal_path") as reveal:
            h.click("a.wav", TRANSCRIPT_COLUMN)
        reveal.assert_called_once_with(Path("/out/a.txt"))

    def test_clicking_another_column_reveals_nothing(self):
        h = self._done()
        with patch("hebrewscribe.ui.app.reveal_path") as reveal:
            h.click("a.wav", "#0")
            h.click("a.wav", "#2")
        reveal.assert_not_called()

    def test_clicking_a_row_with_nothing_to_show_reveals_nothing(self):
        h = ColumnHarness(["a.wav"], statuses={"a.wav": QUEUED})
        with patch("hebrewscribe.ui.app.reveal_path") as reveal:
            h.click("a.wav", TRANSCRIPT_COLUMN)
        reveal.assert_not_called()

    def test_clicking_the_column_heading_reveals_nothing(self):
        # A click above the first row lands on no row at all.
        h = self._done()
        with patch("hebrewscribe.ui.app.reveal_path") as reveal:
            h._on_tree_click(_Click(
                x=int(TRANSCRIPT_COLUMN[1:]) * MockTreeview.COLUMN_WIDTH,
                y=-1))
        reveal.assert_not_called()


class TestAFailedRowExplainsItself(unittest.TestCase):
    """A file that did not work says so and offers the reason."""

    def _failed(self):
        h = ColumnHarness(["a.wav"], statuses={"a.wav": FAILED})
        h.file_errors["a.wav"] = "the model would not load"
        h.refresh_file_tree()
        return h

    def test_the_transcript_column_offers_the_reason(self):
        self.assertEqual(self._failed().cells("a.wav")[2],
                         presenter.transcript_action(FAILED))

    def test_clicking_it_shows_the_error(self):
        h = self._failed()
        with patch("hebrewscribe.ui.app.reveal_path") as reveal:
            h.click("a.wav", TRANSCRIPT_COLUMN)
        reveal.assert_not_called()
        self.assertEqual(h.errors_shown, ["a.wav"])


class TestTheQueueCarriesNoProgress(unittest.TestCase):
    """Progress is stated in one place, the run card — never on a row."""

    def test_no_row_shows_a_percentage(self):
        h = ColumnHarness(["a.wav"], statuses={"a.wav": RUNNING},
                          durations={"a.wav": 3600.0})
        self.assertNotIn("%", "".join(h.cells("a.wav")))

    def test_the_app_keeps_no_per_row_progress_state(self):
        for gone in ("_redraw_tree_progress", "_update_queued_estimates",
                     "_clear_queued_estimates"):
            self.assertFalse(hasattr(TranscriberApp, gone),
                             f"{gone} outlived the Progress column")


if __name__ == "__main__":
    unittest.main()
