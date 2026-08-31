"""Dragging a row to reorder it.

Where the insertion line may land, and what order a drop produces, are
worked out apart from the widgets that draw them: the line never rises
above a file the run has already dealt with, and a drop that would carry
one of those out of its place cannot be aimed in the first place.
"""

import unittest

from hebrewscribe.core.session import DONE, FAILED, QUEUED, RUNNING
from hebrewscribe.ui.app import (
    DRAG_THRESHOLD_PX, drop_index, movable_span, order_after_drop,
)
from tests.helpers import install_row_images


class TestWhereARowMayLand(unittest.TestCase):
    """A row moves within the run of waiting rows around it, so a drop can
    never carry a finished or running file out of its place."""

    def test_an_idle_queue_is_one_span(self):
        self.assertEqual(movable_span([True] * 4, 2), (0, 3))

    def test_a_running_file_at_the_top_floors_the_span(self):
        # done, running, waiting, waiting, waiting
        movable = [False, False, True, True, True]
        self.assertEqual(movable_span(movable, 3), (2, 4))

    def test_a_file_that_did_not_work_mid_list_divides_it(self):
        movable = [True, True, False, True, True]
        self.assertEqual(movable_span(movable, 0), (0, 1))
        self.assertEqual(movable_span(movable, 4), (3, 4))

    def test_a_row_that_cannot_move_is_a_span_of_itself(self):
        self.assertEqual(movable_span([True, False, True], 1), (1, 1))


class TestTheInsertionLine(unittest.TestCase):
    """It sits above the row under the pointer, or below it once the
    pointer is past that row's middle."""

    def test_the_upper_half_lands_above_the_row(self):
        self.assertEqual(drop_index(2, False, (0, 4)), 2)

    def test_the_lower_half_lands_below_it(self):
        self.assertEqual(drop_index(2, True, (0, 4)), 3)

    def test_it_never_rises_above_the_span(self):
        self.assertEqual(drop_index(0, False, (2, 4)), 2)
        self.assertEqual(drop_index(1, True, (2, 4)), 2)

    def test_it_never_falls_past_the_span(self):
        self.assertEqual(drop_index(6, True, (2, 4)), 5)


class TestTheOrderADropProduces(unittest.TestCase):
    def test_moving_a_row_down(self):
        self.assertEqual(order_after_drop(list("abcd"), 0, 3),
                         ["b", "c", "a", "d"])

    def test_moving_a_row_to_the_end(self):
        self.assertEqual(order_after_drop(list("abcd"), 0, 4),
                         ["b", "c", "d", "a"])

    def test_moving_a_row_up(self):
        self.assertEqual(order_after_drop(list("abcd"), 3, 1),
                         ["a", "d", "b", "c"])

    def test_dropping_a_row_where_it_already_is_changes_nothing(self):
        for target in (1, 2):
            self.assertEqual(order_after_drop(list("abcd"), 1, target),
                             ["a", "b", "c", "d"])

    def test_the_result_is_always_a_permutation(self):
        paths = list("abcde")
        for source in range(5):
            for target in range(6):
                self.assertEqual(sorted(order_after_drop(paths, source,
                                                         target)),
                                 sorted(paths))


class TestAPressIsNotYetADrag(unittest.TestCase):
    def test_the_threshold_is_more_than_a_pixel_of_jitter(self):
        self.assertGreaterEqual(DRAG_THRESHOLD_PX, 4)


class _Row:
    """A frame placed over the tree, or not."""

    def __init__(self):
        self.placed = None
        self.forgotten = 0

    def place(self, **kw):
        self.placed = kw

    def place_forget(self):
        self.placed = None
        self.forgotten += 1

    def configure(self, **kw):
        pass

    def winfo_manager(self):
        return "place" if self.placed else ""

    def lift(self):
        pass


class DragHarness:
    """The parts of TranscriberApp that carry a drag from press to drop."""

    from hebrewscribe.ui.app import TranscriberApp as _App

    _is_queued = _App._is_queued
    _is_movable_index = _App._is_movable_index
    _movable_flags = _App._movable_flags
    _drag_press = _App._drag_press
    _path_for_item = _App._path_for_item
    _drag_motion = _App._drag_motion
    _drag_release = _App._drag_release
    _end_drag = _App._end_drag
    _place_drag_row = _App._place_drag_row
    _place_drag_line = _App._place_drag_line
    del _App

    ROW_HEIGHT = 24

    def __init__(self, paths, statuses=None):
        from tests.helpers import install_file_queue
        install_file_queue(self, list(paths), dict(statuses or {}))
        self.file_items = {p: f"I{i}" for i, p in enumerate(self.file_paths)}
        self._drag_path = None
        self._drag_from = None
        self._drag_start_y = 0
        self._drag_target = None
        self._drag_row = _Row()
        self._drag_line = _Row()
        self.file_tree = self
        self.flashed = []

    # -- the tree, reduced to what a drag asks it ---------------------------

    def identify_row(self, y):
        idx = y // self.ROW_HEIGHT
        if y < 0 or idx >= len(self.file_paths):
            return ""
        return f"I{idx}"

    def bbox(self, item_id, column=None):
        idx = int(item_id[1:])
        return (0, idx * self.ROW_HEIGHT, 300, self.ROW_HEIGHT)

    def winfo_width(self):
        return 320

    def selection_set(self, *_items):
        pass

    # -- collaborators ------------------------------------------------------

    def _flash_rows(self, paths):
        self.flashed.append(list(paths))

    def refresh_file_tree(self):
        pass

    def update_overall_summary(self):
        pass

    def _s(self, px):
        return px

    def _tree_file_display(self, name):
        return name

    # -- gestures -----------------------------------------------------------

    class _Event:
        def __init__(self, y, x=10):
            self.x = x
            self.y = y

    def press(self, row):
        self._drag_press(self._Event(row * self.ROW_HEIGHT + 2))

    def drag_to(self, row, half="top"):
        offset = 2 if half == "top" else self.ROW_HEIGHT - 2
        self._drag_motion(self._Event(row * self.ROW_HEIGHT + offset))

    def drop(self):
        self._drag_release(self._Event(0))


class TestTheGesture(unittest.TestCase):
    def _queue(self, statuses=None):
        return DragHarness(["a", "b", "c", "d"], statuses)

    def test_a_press_alone_lifts_nothing(self):
        h = self._queue()
        h.press(1)
        self.assertIsNone(h._drag_row.placed)

    def test_moving_past_the_threshold_lifts_the_row(self):
        h = self._queue()
        h.press(0)
        h.drag_to(2)
        self.assertIsNotNone(h._drag_row.placed)
        self.assertIsNotNone(h._drag_line.placed)

    def test_the_drop_puts_the_row_where_the_line_was(self):
        h = self._queue()
        h.press(0)
        h.drag_to(2, half="bottom")
        h.drop()
        self.assertEqual(h.file_paths, ["b", "c", "a", "d"])
        self.assertEqual(h.flashed, [["a"]])

    def test_a_drop_that_moves_nothing_asks_for_nothing(self):
        h = self._queue()
        h.press(1)
        h.drag_to(1, half="top")
        h.drop()
        self.assertEqual(h.file_paths, ["a", "b", "c", "d"])

    def test_a_row_the_run_holds_never_starts_a_drag(self):
        h = self._queue({"a": RUNNING})
        h.press(0)
        h.drag_to(3)
        self.assertIsNone(h._drag_row.placed)
        h.drop()
        self.assertEqual(h.file_paths, ["a", "b", "c", "d"])

    def test_a_drag_cannot_be_aimed_above_a_running_file(self):
        h = self._queue({"a": DONE, "b": RUNNING})
        h.press(3)
        h.drag_to(0, half="top")
        h.drop()
        self.assertEqual(h.file_paths, ["a", "b", "d", "c"])

    def test_a_failed_row_below_divides_the_list(self):
        h = self._queue({"c": FAILED})
        h.press(0)
        h.drag_to(3, half="bottom")
        h.drop()
        # b and c keep their places: the span a can move in ends at b.
        self.assertEqual(h.file_paths, ["b", "a", "c", "d"])

    def test_everything_is_put_down_after_a_drop(self):
        h = self._queue()
        h.press(0)
        h.drag_to(2)
        h.drop()
        self.assertIsNone(h._drag_row.placed)
        self.assertIsNone(h._drag_line.placed)
        self.assertIsNone(h._drag_path)


class TestWhichRowsCanMove(unittest.TestCase):
    def test_only_the_waiting_ones(self):
        h = DragHarness(["a", "b", "c"],
                        {"a": DONE, "b": RUNNING, "c": QUEUED})
        self.assertEqual(h._movable_flags(), [False, False, True])


class TestThePictureARowCarries(unittest.TestCase):
    """One picture per row says two things: whether the file can be moved,
    and what kind of file it is. A row that cannot move keeps the grip's
    width, so no file name shifts as a run goes."""

    def _harness(self, statuses):
        from hebrewscribe.ui.app import TranscriberApp
        h = DragHarness(list(statuses), statuses)
        h._row_image = TranscriberApp._row_image.__get__(h)
        install_row_images(h)
        return h

    def test_a_waiting_row_carries_the_grip(self):
        h = self._harness({"talk.mp3": QUEUED})
        self.assertEqual(h._row_image("talk.mp3"), "audio+grip")

    def test_no_other_status_does(self):
        for status in (RUNNING, DONE, FAILED, "cancelled"):
            h = self._harness({"talk.mp3": status})
            self.assertEqual(h._row_image("talk.mp3"), "audio+spacer",
                             f"{status} offered a grip")

    def test_a_video_file_is_marked_as_one(self):
        h = self._harness({"lecture.mov": QUEUED})
        self.assertEqual(h._row_image("lecture.mov"), "video+grip")


if __name__ == "__main__":
    unittest.main()
