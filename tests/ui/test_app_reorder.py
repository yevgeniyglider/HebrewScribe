"""Unit tests for queue reorder feature in TranscriberApp.

Tests exercise _move_selected() logic using a lightweight mock that
simulates file_paths, file_items, and Treeview status without requiring
a real Tk instance.
"""

import pytest


# ---------------------------------------------------------------------------
# Mock infrastructure
# ---------------------------------------------------------------------------

class MockTreeview:
    """Minimal Treeview mock that stores items as dicts and supports
    selection, item(), exists(), get_children(), and selection_set()."""

    def __init__(self):
        self._items = {}      # item_id -> {"values": tuple, "tags": tuple}
        self._children = []   # ordered list of item_ids
        self._selection = []  # currently selected item_ids
        self._counter = 0

    ROW_HEIGHT = 20   # px per row, for identify_row
    COLUMN_WIDTH = 100  # px per column, for identify_column

    def insert(self, parent, position, values=(), tags=(), text="",
               image=None):
        self._counter += 1
        item_id = f"I{self._counter:03d}"
        self._items[item_id] = {"values": tuple(values), "tags": tuple(tags),
                                "text": text, "image": image}
        self._children.append(item_id)
        return item_id

    def identify_row(self, y):
        """The row at *y*, on a grid of ROW_HEIGHT-tall rows."""
        idx = int(y) // self.ROW_HEIGHT
        return self._children[idx] if 0 <= idx < len(self._children) else ""

    def identify_column(self, x):
        """The column at *x*, on a grid of COLUMN_WIDTH-wide columns —
        "#0" is the tree column, "#1" onwards the value columns.

        A test that cares which column it is in can set ``column_at`` and
        say so directly rather than working out an x.
        """
        if getattr(self, "column_at", None) is not None:
            return self.column_at
        return f"#{int(x) // self.COLUMN_WIDTH}"

    def identify_region(self, x, y):
        """Which part of the tree *x*, *y* is over. "cell" unless a test
        says otherwise."""
        return getattr(self, "region", "cell")

    def item(self, item_id, key=None, **kwargs):
        if key is not None:
            return self._items[item_id][key]
        if kwargs:
            for k, v in kwargs.items():
                self._items[item_id][k] = v
        return self._items[item_id]

    def exists(self, item_id):
        return item_id in self._items

    def selection(self):
        return tuple(self._selection)

    def selection_set(self, *items):
        self._selection = list(items)

    def get_children(self, parent=""):
        return tuple(self._children)

    def index(self, item_id):
        return self._children.index(item_id)

    def delete(self, item_id):
        self._items.pop(item_id, None)
        if item_id in self._children:
            self._children.remove(item_id)

    def see(self, item_id):
        pass  # no-op in test

    def tag_configure(self, *args, **kwargs):
        pass

    def bind(self, *args, **kwargs):
        pass

    def heading(self, *args, **kwargs):
        pass

    def column(self, *args, **kwargs):
        pass

    def configure(self, **kwargs):
        pass

    def config(self, **kwargs):
        pass

    def grid(self, **kwargs):
        pass

    def bbox(self, *args, **kwargs):
        return None


class ReorderHarness:
    """Mimics the subset of TranscriberApp needed by _move_selected().

    Attributes:
        file_paths: The queue order.
        file_items: Maps path -> item_id.
        statuses: Maps path -> status code (e.g. "queued", "running").
    """

    def __init__(self, paths, statuses=None):
        """
        paths: list of path strings
        statuses: dict path -> status code (default all "queued")
        """
        from tests.helpers import install_file_queue
        if statuses is None:
            statuses = {p: "queued" for p in paths}
        # The queue holds the statuses, because that is where _move_selected
        # reads them; the rows below are drawn from it.
        install_file_queue(self, paths, statuses)
        self.file_items = {}
        self.file_tree = MockTreeview()
        self.worker_thread = None  # no batch running
        self._run_locked = False
        self.file_durations = {}
        self.file_errors = {}
        self._tree_progress = {}
        self._build_tree()

    def _build_tree(self):
        """Populate the mock Treeview from file_paths and statuses."""
        self.file_tree._items.clear()
        self.file_tree._children.clear()
        self.file_tree._counter = 0
        self.file_items.clear()
        for idx, path in enumerate(self.file_paths):
            status = self.file_status.get(path, "queued")
            ordinal = idx + 1
            item_id = self.file_tree.insert(
                "", "end", text=path.split("/")[-1],
                values=("", status, ""), tags=(status,)
            )
            self.file_items[path] = item_id

    def select(self, paths):
        """Set treeview selection to the given paths."""
        items = [self.file_items[p] for p in paths]
        self.file_tree.selection_set(*items)

    # --- Methods called by _move_selected ---

    def refresh_file_tree(self):
        """Rebuild the tree from current file_paths (simplified)."""
        self._build_tree()

    def update_overall_summary(self, **kw):
        pass

    def _flash_rows(self, paths, **kw):
        pass

    def _update_move_button_state(self):
        pass

    def _set_button_enabled(self, btn, enabled):
        btn.enabled = enabled

    def _redraw_tree_progress(self):
        pass

    def _update_empty_state(self):
        pass

    # --- Imported from TranscriberApp ---

    def _is_queued(self, path_str):
        from hebrewscribe.ui.app import TranscriberApp
        return TranscriberApp._is_queued(self, path_str)

    def _is_movable_index(self, idx):
        from hebrewscribe.ui.app import TranscriberApp
        return TranscriberApp._is_movable_index(self, idx)

    def _run_active(self):
        from hebrewscribe.ui.app import TranscriberApp
        return TranscriberApp._run_active(self)

    def _reordered(self, direction):
        # The order a move would produce, computed and not applied — the one
        # place that decides whether a direction is open at all.
        from hebrewscribe.ui.app import TranscriberApp
        return TranscriberApp._reordered(self, direction)

    def _move_selected(self, direction):
        # Import the actual method logic — we bind it from the real class
        from hebrewscribe.ui.app import TranscriberApp
        TranscriberApp._move_selected(self, direction)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def paths_order(harness):
    """Return the current file_paths (just filenames for readability)."""
    return list(harness.file_paths)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestMoveUp:
    def test_move_single_up(self):
        h = ReorderHarness(["a", "b", "c"])
        h.select(["b"])
        h._move_selected("up")
        assert paths_order(h) == ["b", "a", "c"]

    def test_move_up_at_boundary(self):
        h = ReorderHarness(["a", "b", "c"])
        h.select(["a"])
        h._move_selected("up")
        assert paths_order(h) == ["a", "b", "c"]

    def test_multi_select_block_up(self):
        h = ReorderHarness(["a", "b", "c", "d"])
        h.select(["c", "d"])
        h._move_selected("up")
        assert paths_order(h) == ["a", "c", "d", "b"]

    def test_blocked_by_immovable(self):
        h = ReorderHarness(["a", "b", "c"], statuses={"a": "running", "b": "queued", "c": "queued"})
        h.select(["b"])
        h._move_selected("up")
        # b can't move past the running row a
        assert paths_order(h) == ["a", "b", "c"]


class TestMoveDown:
    def test_move_single_down(self):
        h = ReorderHarness(["a", "b", "c"])
        h.select(["b"])
        h._move_selected("down")
        assert paths_order(h) == ["a", "c", "b"]

    def test_move_down_at_boundary(self):
        h = ReorderHarness(["a", "b", "c"])
        h.select(["c"])
        h._move_selected("down")
        assert paths_order(h) == ["a", "b", "c"]

    def test_multi_select_block_down(self):
        h = ReorderHarness(["a", "b", "c", "d"])
        h.select(["a", "b"])
        h._move_selected("down")
        assert paths_order(h) == ["c", "a", "b", "d"]


class TestMoveToTop:
    def test_move_to_top(self):
        h = ReorderHarness(["a", "b", "c"])
        h.select(["c"])
        h._move_selected("top")
        assert paths_order(h) == ["c", "a", "b"]

    def test_move_to_top_with_immovable_above(self):
        h = ReorderHarness(["a", "b", "c", "d"],
                           statuses={"a": "done", "b": "queued", "c": "queued", "d": "queued"})
        h.select(["d"])
        h._move_selected("top")
        # d should land just after the immovable Done row
        assert paths_order(h) == ["a", "d", "b", "c"]


class TestMoveToBottom:
    def test_move_to_bottom(self):
        h = ReorderHarness(["a", "b", "c"])
        h.select(["a"])
        h._move_selected("bottom")
        assert paths_order(h) == ["b", "c", "a"]

    def test_move_to_bottom_with_immovable_below(self):
        h = ReorderHarness(["a", "b", "c", "d"],
                           statuses={"a": "queued", "b": "queued", "c": "queued", "d": "failed"})
        h.select(["a"])
        h._move_selected("bottom")
        # a should land just before the immovable Failed row
        assert paths_order(h) == ["b", "c", "a", "d"]


class TestEdgeCases:
    def test_mixed_selection(self):
        """Only Queued rows move; Done rows in the selection are ignored."""
        h = ReorderHarness(["a", "b", "c"],
                           statuses={"a": "done", "b": "queued", "c": "queued"})
        h.select(["a", "c"])
        h._move_selected("up")
        # a is Done (ignored), c moves up past b
        assert paths_order(h) == ["a", "c", "b"]

    def test_all_immovable(self):
        h = ReorderHarness(["a", "b", "c"],
                           statuses={"a": "running", "b": "done", "c": "failed"})
        h.select(["a", "b", "c"])
        h._move_selected("up")
        assert paths_order(h) == ["a", "b", "c"]

    def test_empty_selection(self):
        h = ReorderHarness(["a", "b", "c"])
        # No selection
        h._move_selected("up")
        assert paths_order(h) == ["a", "b", "c"]

    def test_noncontiguous_multi_select_up(self):
        h = ReorderHarness(["a", "b", "c", "d", "e"])
        h.select(["b", "d"])
        h._move_selected("up")
        # b moves to index 0, d moves to index 2
        assert paths_order(h) == ["b", "a", "d", "c", "e"]

    def test_single_file_queue(self):
        """Moving the only file in the queue is a no-op for all directions."""
        for direction in ("up", "down", "top", "bottom"):
            h = ReorderHarness(["a"])
            h.select(["a"])
            h._move_selected(direction)
            assert paths_order(h) == ["a"], f"Failed for direction={direction}"

    def test_all_selected_move_up_noop(self):
        """Selecting every Queued row and moving up — no room, no-op."""
        h = ReorderHarness(["a", "b", "c"])
        h.select(["a", "b", "c"])
        h._move_selected("up")
        assert paths_order(h) == ["a", "b", "c"]

    def test_all_selected_move_down_noop(self):
        """Selecting every Queued row and moving down — no room, no-op."""
        h = ReorderHarness(["a", "b", "c"])
        h.select(["a", "b", "c"])
        h._move_selected("down")
        assert paths_order(h) == ["a", "b", "c"]

    def test_noncontiguous_multi_select_down(self):
        """Non-contiguous selection moving down — each moves independently."""
        h = ReorderHarness(["a", "b", "c", "d", "e"])
        h.select(["b", "d"])
        h._move_selected("down")
        # b→index 2, d→index 4
        assert paths_order(h) == ["a", "c", "b", "e", "d"]

    def test_immovable_wall_between_selected(self):
        """Immovable row between two selected Queued rows partitions movement."""
        h = ReorderHarness(["a", "b", "c", "d", "e"],
                           statuses={"a": "queued", "b": "queued", "c": "running",
                                     "d": "queued", "e": "queued"})
        h.select(["b", "d"])
        h._move_selected("up")
        # b moves up past a; d can't move past Running c
        assert paths_order(h) == ["b", "a", "c", "d", "e"]

    def test_blocked_by_immovable_down(self):
        """Queued row can't move down past an immovable row."""
        h = ReorderHarness(["a", "b", "c"],
                           statuses={"a": "queued", "b": "done", "c": "queued"})
        h.select(["a"])
        h._move_selected("down")
        # a can't move past Done row b
        assert paths_order(h) == ["a", "b", "c"]

    def test_already_at_top_move_top_noop(self):
        """Moving to top when already at topmost valid position is a no-op."""
        h = ReorderHarness(["a", "b", "c"])
        h.select(["a"])
        h._move_selected("top")
        assert paths_order(h) == ["a", "b", "c"]

    def test_already_at_bottom_move_bottom_noop(self):
        """Moving to bottom when already at bottommost valid position."""
        h = ReorderHarness(["a", "b", "c"])
        h.select(["c"])
        h._move_selected("bottom")
        assert paths_order(h) == ["a", "b", "c"]

    def test_multi_select_move_to_top(self):
        """Multi-select move to top preserves internal order."""
        h = ReorderHarness(["a", "b", "c", "d", "e"])
        h.select(["d", "e"])
        h._move_selected("top")
        assert paths_order(h) == ["d", "e", "a", "b", "c"]

    def test_multi_select_move_to_bottom(self):
        """Multi-select move to bottom preserves internal order."""
        h = ReorderHarness(["a", "b", "c", "d", "e"])
        h.select(["a", "b"])
        h._move_selected("bottom")
        assert paths_order(h) == ["c", "d", "e", "a", "b"]

    def test_repeated_move_up(self):
        """Two consecutive move-ups accumulate correctly."""
        h = ReorderHarness(["a", "b", "c", "d"])
        h.select(["d"])
        h._move_selected("up")
        assert paths_order(h) == ["a", "b", "d", "c"]
        # After refresh, re-select d and move again
        h.select(["d"])
        h._move_selected("up")
        assert paths_order(h) == ["a", "d", "b", "c"]

    def test_multiple_immovable_walls_at_top(self):
        """Move to top with multiple immovable rows at the start."""
        h = ReorderHarness(["a", "b", "c", "d", "e"],
                           statuses={"a": "running", "b": "done", "c": "queued",
                                     "d": "queued", "e": "queued"})
        h.select(["e"])
        h._move_selected("top")
        # e lands right after the two immovable rows
        assert paths_order(h) == ["a", "b", "e", "c", "d"]

    def test_move_to_bottom_with_multiple_immovable_at_end(self):
        """Move to bottom with multiple immovable rows at the end."""
        h = ReorderHarness(["a", "b", "c", "d", "e"],
                           statuses={"a": "queued", "b": "queued", "c": "queued",
                                     "d": "done", "e": "failed"})
        h.select(["a"])
        h._move_selected("bottom")
        # a lands just before the immovable tail
        assert paths_order(h) == ["b", "c", "a", "d", "e"]


def test_reordering_works_while_a_run_is_going():
    """A run takes each file as it reaches it, so the files it has not
    reached can be put in any order while it continues."""
    h = ReorderHarness(["a.wav", "b.wav", "c.wav"],
                       statuses={"a.wav": "running", "b.wav": "queued",
                                 "c.wav": "queued"})
    h.select(["c.wav"])
    h._run_locked = True
    h._move_selected("up")
    assert h.file_paths == ["a.wav", "c.wav", "b.wav"]


def test_the_file_a_run_is_on_keeps_its_place():
    h = ReorderHarness(["a.wav", "b.wav", "c.wav"],
                       statuses={"a.wav": "running", "b.wav": "queued",
                                 "c.wav": "queued"})
    h.select(["a.wav"])
    h._run_locked = True
    h._move_selected("bottom")
    assert h.file_paths == ["a.wav", "b.wav", "c.wav"]


def test_a_file_the_worker_has_taken_cannot_be_moved_either():
    """It still reads as waiting until the display catches up, so only the
    claim recorded at hand-out says its place is settled."""
    h = ReorderHarness(["a.wav", "b.wav", "c.wav"])
    h._run_locked = True
    assert h._queue.next_file() == "a.wav"
    h.select(["c.wav"])
    h._move_selected("top")
    assert h.file_paths == ["a.wav", "b.wav", "c.wav"]
