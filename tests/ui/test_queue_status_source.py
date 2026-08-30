"""A file's status lives in the queue; the rows render it.

The queue is what schedules a run — it hands out the next file whose status
reads Queued — so a status the display holds only as cell text is a status the
worker cannot act on. These tests pin the direction of travel: every decision
reads ``file_status``, the rows are drawn from it, and nothing reads a status
back out of a cell.

The queue holds codes. The word beside a file is composed in the presenter, so
these tests read the cells through it rather than repeating the wording.

Each harness below is built with the queue and the cells deliberately
disagreeing. That is not a state the app can reach; it is what tells a test
reading the queue apart from one reading the row.
"""

import unittest
from pathlib import Path

from hebrewscribe.core.session import CANCELLED, DONE, FAILED, QUEUED, RUNNING
from hebrewscribe.ui import presenter
from hebrewscribe.ui.app import (PAUSED, TRANSCRIPT_COLUMN,
                                 UNREADABLE, TranscriberApp)
from tests.helpers import install_file_queue
from tests.ui.test_app_reorder import MockTreeview


class StatusHarness:
    """The parts of TranscriberApp the queue's status logic touches."""

    _count_by_status = TranscriberApp._count_by_status
    _is_queued = TranscriberApp._is_queued
    _is_movable_index = TranscriberApp._is_movable_index
    _retryable_paths = TranscriberApp._retryable_paths
    _is_queued = TranscriberApp._is_queued
    _row_grip = TranscriberApp._row_grip
    _row_cells = TranscriberApp._row_cells
    _shown_status = TranscriberApp._shown_status
    _transcript_cell = TranscriberApp._transcript_cell
    _status_tag = staticmethod(TranscriberApp._status_tag)
    set_tree_row = TranscriberApp.set_tree_row
    _row_tags = TranscriberApp._row_tags
    refresh_file_tree = TranscriberApp.refresh_file_tree

    def __init__(self, paths, statuses=None, cell_statuses=None):
        install_file_queue(self, paths, statuses or {})
        self.file_items = {}
        self.file_tree = MockTreeview()
        self.file_durations = {}
        self.file_errors = {}
        self._grip_image = "grip"
        self._grip_blank = "spacer"
        self.file_outputs = {}
        self._reading_path = None
        self._run_paused = False
        self._build_tree(cell_statuses or {})

    def _build_tree(self, cell_statuses):
        for idx, path in enumerate(self.file_paths):
            shown = presenter.status_text(cell_statuses.get(path, QUEUED))
            item_id = self.file_tree.insert(
                "", "end", text=Path(path).name, values=("", shown, ""))
            self.file_items[path] = item_id

    def cell_status(self, path):
        return self.file_tree.item(self.file_items[path], "values")[1]

    # -- collaborators the borrowed methods call --------------------------

    def _tree_file_display(self, name):
        return name

    _transcript_cell_offer = TranscriberApp._transcript_cell_offer

    def _path_for_item(self, item_id):
        for path, iid in self.file_items.items():
            if iid == item_id:
                return path
        return ""

    def _update_empty_state(self):
        pass

    def sync_queue_bars(self):
        pass


class TestDecisionsReadTheQueue(unittest.TestCase):
    """What the queue says is what the app acts on."""

    def test_the_counts_come_from_the_queue(self):
        h = StatusHarness(
            ["a.wav", "b.wav", "c.wav"],
            statuses={"a.wav": DONE, "b.wav": FAILED, "c.wav": QUEUED})
        self.assertEqual(
            h._count_by_status(),
            {QUEUED: 1, DONE: 1, FAILED: 1, RUNNING: 0, CANCELLED: 0})

    def test_a_file_with_no_recorded_status_counts_as_queued(self):
        # The queue treats an unrecorded path as runnable, because a file is
        # runnable from the moment it is added.
        h = StatusHarness(["a.wav"], statuses={})
        self.assertEqual(h._count_by_status()[QUEUED], 1)

    def test_a_row_is_movable_by_the_queue_not_by_its_cell(self):
        h = StatusHarness(["a.wav", "b.wav"],
                          statuses={"a.wav": RUNNING, "b.wav": QUEUED},
                          cell_statuses={"a.wav": QUEUED, "b.wav": QUEUED})
        self.assertFalse(h._is_movable_index(0))
        self.assertTrue(h._is_movable_index(1))

    def test_a_retry_takes_the_failed_and_cancelled_files(self):
        h = StatusHarness(
            ["a.wav", "b.wav", "c.wav", "d.wav"],
            statuses={"a.wav": FAILED, "b.wav": DONE, "c.wav": CANCELLED,
                      "d.wav": QUEUED},
            cell_statuses={p: QUEUED for p in
                           ("a.wav", "b.wav", "c.wav", "d.wav")})
        self.assertEqual(h._retryable_paths(), ["a.wav", "c.wav"])


class TestTheRowsAreDrawnFromTheQueue(unittest.TestCase):
    """A rebuild renders the queue; it never adopts what the cells said."""

    def test_a_rebuild_leaves_the_queue_untouched(self):
        h = StatusHarness(["a.wav", "b.wav"],
                          statuses={"a.wav": DONE, "b.wav": FAILED},
                          cell_statuses={"a.wav": QUEUED, "b.wav": QUEUED})
        h.refresh_file_tree()
        self.assertEqual(h.file_status, {"a.wav": DONE, "b.wav": FAILED})

    def test_a_rebuild_writes_the_queue_into_the_cells(self):
        h = StatusHarness(["a.wav"], statuses={"a.wav": DONE},
                          cell_statuses={"a.wav": QUEUED})
        h.refresh_file_tree()
        self.assertEqual(h.cell_status("a.wav"), presenter.status_text(DONE))

    def test_a_rebuild_tags_the_row_by_the_queue_status(self):
        h = StatusHarness(["a.wav"], statuses={"a.wav": FAILED},
                          cell_statuses={"a.wav": QUEUED})
        h.refresh_file_tree()
        item_id = h.file_items["a.wav"]
        self.assertIn("failed", h.file_tree.item(item_id, "tags"))


class TestSetTreeRowRecordsTheStatus(unittest.TestCase):
    """One write reaches both the queue and the row that shows it."""

    def test_the_new_status_reaches_the_queue(self):
        h = StatusHarness(["a.wav"])
        h.set_tree_row("a.wav", status=RUNNING)
        self.assertEqual(h.file_status["a.wav"], RUNNING)

    def test_the_cell_carries_the_word_for_the_code(self):
        h = StatusHarness(["a.wav"])
        h.set_tree_row("a.wav", status=RUNNING)
        self.assertEqual(h.cell_status("a.wav"),
                         presenter.status_text(RUNNING))

    def test_a_row_written_without_a_status_keeps_the_queue_s_own(self):
        h = StatusHarness(["a.wav"], statuses={"a.wav": RUNNING},
                          cell_statuses={"a.wav": QUEUED})
        h.set_tree_row("a.wav")
        self.assertEqual(h.file_status["a.wav"], RUNNING)
        self.assertEqual(h.cell_status("a.wav"),
                         presenter.status_text(RUNNING))

    def test_a_status_for_a_file_with_no_row_is_not_recorded(self):
        # A row removed mid-run still draws events; they must not put its
        # status back into a queue the file has left.
        h = StatusHarness(["a.wav"])
        h.set_tree_row("gone.wav", status=DONE)
        self.assertNotIn("gone.wav", h.file_status)


class TestAFileThatCannotBeRead(unittest.TestCase):
    """A file the probe could not measure says so on its row.

    Before this, a file with no bytes, no audio stream, or no longer at the
    path it was added from drew exactly the row of a healthy file whose probe
    had not landed yet — same word, same colour, same empty duration — and
    stayed that way until a run reached it and failed.

    It is a display state, not an engine status: the queue still holds the
    file as Queued, because the run is what decides whether it can be
    transcribed. Only the word changes.
    """

    def test_the_row_says_the_file_cannot_be_read(self):
        h = StatusHarness(["a.wav", "b.wav"])
        h.file_unreadable.add("b.wav")
        h.refresh_file_tree()
        self.assertEqual(h.cell_status("a.wav"),
                         presenter.status_text(QUEUED))
        self.assertEqual(h.cell_status("b.wav"),
                         presenter.status_text(UNREADABLE))

    def test_the_colour_follows_the_word(self):
        h = StatusHarness(["a.wav"])
        h.file_unreadable.add("a.wav")
        h.refresh_file_tree()
        tags = h.file_tree.item(h.file_items["a.wav"], "tags")
        self.assertIn(UNREADABLE, tags)

    def test_the_queue_still_holds_it_as_waiting(self):
        """The run decides what can be transcribed; the probe only reports."""
        h = StatusHarness(["a.wav"], statuses={"a.wav": QUEUED})
        h.file_unreadable.add("a.wav")
        h.refresh_file_tree()
        self.assertEqual(h.file_status["a.wav"], QUEUED)
        self.assertTrue(h._is_queued("a.wav"))
        self.assertEqual(h._count_by_status()[QUEUED], 1)

    def test_a_file_the_run_has_reached_keeps_the_run_s_word(self):
        """Once a run has an answer, it outranks the probe's."""
        for status in (RUNNING, DONE, FAILED, CANCELLED):
            with self.subTest(status=status):
                h = StatusHarness(["a.wav"], statuses={"a.wav": status})
                h.file_unreadable.add("a.wav")
                h.refresh_file_tree()
                self.assertEqual(h.cell_status("a.wav"),
                                 presenter.status_text(status))

    def test_a_measured_file_is_never_marked(self):
        h = StatusHarness(["a.wav"])
        h.file_durations["a.wav"] = 5.9
        h.refresh_file_tree()
        self.assertEqual(h.cell_status("a.wav"),
                         presenter.status_text(QUEUED))


class TestAPausedRunSaysSoOnTheRow(unittest.TestCase):
    """A pause is a state of the run, not of the file: the queue goes on
    holding the file as running, and only the word changes."""

    def _paused(self):
        h = StatusHarness(["a.wav", "b.wav"],
                          statuses={"a.wav": RUNNING, "b.wav": QUEUED})
        h._run_paused = True
        h.refresh_file_tree()
        return h

    def test_the_row_under_way_reads_paused(self):
        h = self._paused()
        self.assertEqual(h.cell_status("a.wav"),
                         presenter.status_text(PAUSED))

    def test_the_queue_still_holds_it_as_running(self):
        h = self._paused()
        self.assertEqual(h.file_status["a.wav"], RUNNING)

    def test_the_row_carries_the_paused_tag(self):
        h = self._paused()
        tags = h.file_tree.item(h.file_items["a.wav"], "tags")
        self.assertIn(PAUSED, tags)

    def test_the_files_still_waiting_are_untouched(self):
        h = self._paused()
        self.assertEqual(h.cell_status("b.wav"),
                         presenter.status_text(QUEUED))

    def test_resuming_gives_the_word_back(self):
        h = self._paused()
        h._run_paused = False
        h.refresh_file_tree()
        self.assertEqual(h.cell_status("a.wav"),
                         presenter.status_text(RUNNING))

    def test_a_finished_row_is_not_repainted_by_a_pause(self):
        """Only the file in hand is paused; the rest keep their answers."""
        h = StatusHarness(["a.wav"], statuses={"a.wav": DONE})
        h._run_paused = True
        h.refresh_file_tree()
        self.assertEqual(h.cell_status("a.wav"),
                         presenter.status_text(DONE))


class _Pointer:
    """Where the pointer is, as the tree reports it."""

    def __init__(self, x, y):
        self.x, self.y = x, y


class TestTheTranscriptCellShowsItIsAControl(unittest.TestCase):
    """A Treeview cannot colour one cell, so the cursor is what tells the
    cell apart from the rest of the row — which does something else."""

    def _harness(self):
        h = StatusHarness(["a.wav", "b.wav"],
                          statuses={"a.wav": DONE, "b.wav": QUEUED})
        h.file_outputs["a.wav"] = ["a.txt"]
        h.refresh_file_tree()
        h.file_tree.region = "cell"
        h.file_tree.column_at = None
        return h

    def test_a_finished_row_offers_the_folder(self):
        h = self._harness()
        h.file_tree.column_at = TRANSCRIPT_COLUMN
        assert h._transcript_cell_offer(_Pointer(400, 0)) == "In folder"

    def test_the_rest_of_the_row_offers_nothing(self):
        h = self._harness()
        h.file_tree.column_at = "#1"
        assert h._transcript_cell_offer(_Pointer(40, 0)) == ""

    def test_a_waiting_row_offers_nothing(self):
        h = self._harness()
        h.file_tree.column_at = TRANSCRIPT_COLUMN
        assert h._transcript_cell_offer(_Pointer(400, 28)) == ""

    def test_the_headings_are_not_a_cell(self):
        h = self._harness()
        h.file_tree.column_at = TRANSCRIPT_COLUMN
        h.file_tree.region = "heading"
        assert h._transcript_cell_offer(_Pointer(400, 0)) == ""


if __name__ == "__main__":
    unittest.main()
