"""A file's status lives in the queue; the rows render it.

The queue is what schedules a run — it hands out the next file whose status
reads Queued — so a status the display holds only as cell text is a status the
worker cannot act on. These tests pin the direction of travel: every decision
reads ``file_status``, the rows are drawn from it, and nothing reads a status
back out of a cell.

Each harness below is built with the queue and the cells deliberately
disagreeing. That is not a state the app can reach; it is what tells a test
reading the queue apart from one reading the row.
"""

import unittest
from pathlib import Path

from hebrewscribe.core.session import QUEUED
from hebrewscribe.ui.app import TranscriberApp
from tests.helpers import install_file_queue
from tests.ui.test_app_reorder import MockTreeview


class StatusHarness:
    """The parts of TranscriberApp the queue's status logic touches."""

    _count_by_status = TranscriberApp._count_by_status
    _is_queued = TranscriberApp._is_queued
    _is_movable_index = TranscriberApp._is_movable_index
    _status_tag = staticmethod(TranscriberApp._status_tag)
    set_tree_row = TranscriberApp.set_tree_row
    refresh_file_tree = TranscriberApp.refresh_file_tree

    def __init__(self, paths, statuses=None, cell_statuses=None):
        install_file_queue(self, paths, statuses or {})
        self.file_items = {}
        self.file_tree = MockTreeview()
        self.file_durations = {}
        self.file_errors = {}
        self._tree_progress = {}
        self._build_tree(cell_statuses or {})

    def _build_tree(self, cell_statuses):
        for idx, path in enumerate(self.file_paths):
            shown = cell_statuses.get(path, QUEUED)
            item_id = self.file_tree.insert(
                "", "end",
                values=(idx + 1, shown, "", "", Path(path).name, path))
            self.file_items[path] = item_id

    def cell_status(self, path):
        return self.file_tree.item(self.file_items[path], "values")[1]

    # -- collaborators the borrowed methods call --------------------------

    def _tree_file_display(self, name):
        return name

    def _redraw_tree_progress(self):
        pass

    def _update_empty_state(self):
        pass

    def sync_queue_bars(self):
        pass


class TestDecisionsReadTheQueue(unittest.TestCase):
    """What the queue says is what the app acts on."""

    def test_the_counts_come_from_the_queue(self):
        h = StatusHarness(
            ["a.wav", "b.wav", "c.wav"],
            statuses={"a.wav": "Done", "b.wav": "Failed", "c.wav": QUEUED})
        self.assertEqual(
            h._count_by_status(),
            {"Queued": 1, "Done": 1, "Failed": 1, "Running": 0,
             "Cancelled": 0})

    def test_a_file_with_no_recorded_status_counts_as_queued(self):
        # The queue treats an unrecorded path as runnable, because a file is
        # runnable from the moment it is added.
        h = StatusHarness(["a.wav"], statuses={})
        self.assertEqual(h._count_by_status()["Queued"], 1)

    def test_a_row_is_movable_by_the_queue_not_by_its_cell(self):
        h = StatusHarness(["a.wav", "b.wav"],
                          statuses={"a.wav": "Running", "b.wav": QUEUED},
                          cell_statuses={"a.wav": QUEUED, "b.wav": QUEUED})
        self.assertFalse(h._is_movable_index(0))
        self.assertTrue(h._is_movable_index(1))


class TestTheRowsAreDrawnFromTheQueue(unittest.TestCase):
    """A rebuild renders the queue; it never adopts what the cells said."""

    def test_a_rebuild_leaves_the_queue_untouched(self):
        h = StatusHarness(["a.wav", "b.wav"],
                          statuses={"a.wav": "Done", "b.wav": "Failed"},
                          cell_statuses={"a.wav": QUEUED, "b.wav": QUEUED})
        h.refresh_file_tree()
        self.assertEqual(h.file_status,
                         {"a.wav": "Done", "b.wav": "Failed"})

    def test_a_rebuild_writes_the_queue_into_the_cells(self):
        h = StatusHarness(["a.wav"], statuses={"a.wav": "Done"},
                          cell_statuses={"a.wav": QUEUED})
        h.refresh_file_tree()
        self.assertEqual(h.cell_status("a.wav"), "Done")

    def test_a_rebuild_tags_the_row_by_the_queue_status(self):
        h = StatusHarness(["a.wav"], statuses={"a.wav": "Failed"},
                          cell_statuses={"a.wav": QUEUED})
        h.refresh_file_tree()
        item_id = h.file_items["a.wav"]
        self.assertIn("failed", h.file_tree.item(item_id, "tags"))


class TestSetTreeRowRecordsTheStatus(unittest.TestCase):
    """One write reaches both the queue and the row that shows it."""

    def test_the_new_status_reaches_the_queue(self):
        h = StatusHarness(["a.wav"])
        h.set_tree_row("a.wav", status="Running")
        self.assertEqual(h.file_status["a.wav"], "Running")

    def test_the_new_status_reaches_the_cell(self):
        h = StatusHarness(["a.wav"])
        h.set_tree_row("a.wav", status="Running")
        self.assertEqual(h.cell_status("a.wav"), "Running")

    def test_a_row_written_without_a_status_keeps_the_queue_s_own(self):
        h = StatusHarness(["a.wav"], statuses={"a.wav": "Running"},
                          cell_statuses={"a.wav": QUEUED})
        h.set_tree_row("a.wav", progress_text="12%")
        self.assertEqual(h.file_status["a.wav"], "Running")
        self.assertEqual(h.cell_status("a.wav"), "Running")

    def test_a_status_for_a_file_with_no_row_is_not_recorded(self):
        # A row removed mid-run still draws events; they must not put its
        # status back into a queue the file has left.
        h = StatusHarness(["a.wav"])
        h.set_tree_row("gone.wav", status="Done")
        self.assertNotIn("gone.wav", h.file_status)


if __name__ == "__main__":
    unittest.main()
