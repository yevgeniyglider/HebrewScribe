"""Every event kind the app can receive has a branch in the dispatcher.

A dropped event is silent, and a dropped terminal event leaves the controls
locked — so the dispatcher must carry a branch for the whole registry
(core/events.py) plus the GUI's own extension set, and the two sets must not
overlap.
"""

import ast
import unittest
from pathlib import Path

from hebrewscribe.core import events
from hebrewscribe.ui.app import TranscriberApp

APP_SOURCE = (Path(__file__).parent.parent.parent
              / "hebrewscribe" / "ui" / "app.py")
# Parsed once: the module is large and every test walks the same tree.
_APP_TREE = ast.parse(APP_SOURCE.read_text(encoding="utf-8"))


def _handled_kinds(func_name, class_name=None):
    """The literal kinds compared against ``kind`` inside *func_name*."""
    tree = _APP_TREE
    scope = tree
    if class_name is not None:
        scope = next(node for node in ast.walk(tree)
                     if isinstance(node, ast.ClassDef)
                     and node.name == class_name)
    func = next(node for node in ast.walk(scope)
                if isinstance(node, ast.FunctionDef)
                and node.name == func_name)
    kinds = set()
    for node in ast.walk(func):
        if not isinstance(node, ast.Compare):
            continue
        names = [n.id for n in ast.walk(node) if isinstance(n, ast.Name)]
        if "kind" not in names:
            continue
        for c in ast.walk(node):
            if isinstance(c, ast.Constant) and isinstance(c.value, str):
                kinds.add(c.value)
    return kinds


def _branch_calls(kind):
    """Every ``self.<name>(…)`` the dispatcher makes in *kind*'s branch."""
    func = next(node for node in ast.walk(_APP_TREE)
                if isinstance(node, ast.FunctionDef)
                and node.name == "_handle_event")
    for node in ast.walk(func):
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if not (isinstance(test, ast.Compare)
                and isinstance(test.left, ast.Name)
                and test.left.id == "kind"
                and isinstance(test.comparators[0], ast.Constant)
                and test.comparators[0].value == kind):
            continue
        return {call.func.attr
                for stmt in node.body for call in ast.walk(stmt)
                if isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name)
                and call.func.value.id == "self"}
    raise AssertionError(f"the dispatcher has no branch for {kind!r}")


class TestEveryWayARunEndsReturnsTheWindow(unittest.TestCase):
    """A run ends three ways: it finishes, it fails at the settings, or the
    worker crashes. All three hand the window back the same way — the
    running file's card goes, and the plan that Start would run returns
    with it. Start is a control inside that card, so a branch that leaves
    it out leaves no way to start the next run."""

    ENDINGS = ("done", "failed", "fatal_error")

    def test_the_plan_comes_back_however_a_run_ends(self):
        for kind in self.ENDINGS:
            self.assertIn("_show_plan_card", _branch_calls(kind),
                          f"a {kind} run leaves no Start button on screen")

    def test_the_running_card_goes_however_a_run_ends(self):
        # A finished run puts its outcome where the run card was; the two
        # failure endings simply take it down.
        self.assertIn("_show_result_card", _branch_calls("done"))
        for kind in ("failed", "fatal_error"):
            self.assertIn("_hide_run_card", _branch_calls(kind),
                          f"a {kind} run leaves its progress on screen")

    def test_the_controls_are_released_however_a_run_ends(self):
        for kind in self.ENDINGS:
            self.assertIn("set_controls_running", _branch_calls(kind))

    def test_a_run_that_died_before_a_file_says_why(self):
        # Nothing in the queue carries the reason: no file was reached, so
        # no row can be opened for it. The panel states it instead, and
        # keeps stating it — a focused window is only rung, not told.
        for kind in ("failed", "fatal_error"):
            self.assertIn("_show_run_error", _branch_calls(kind),
                          f"a {kind} run gives no reason on screen")


class TestStoppingDictationRestoresThePanel(unittest.TestCase):
    """Dictation replaces the plan card, and Start lives inside it. The
    branch that ends a dictation session is the one that has to hand the
    card back."""

    def test_the_plan_comes_back_when_recording_stops(self):
        self.assertIn("_show_plan_card", _branch_calls("rec_stopped"),
                      "dictation ends with no Start button on screen")


class TestDispatcherCoversTheRegistry(unittest.TestCase):

    def test_every_registered_kind_has_a_branch(self):
        # The self-test runs against its own silent host, so its step events
        # are consumed there and deliberately never reach _handle_event.
        handled = _handled_kinds("_handle_event")
        selftest_handled = _handled_kinds("post_event",
                                          class_name="_SelfTestHost")
        expected = events.EVENT_KINDS | TranscriberApp._UI_EVENT_KINDS
        self.assertIn(events.SELFTEST_PROGRESS, selftest_handled)
        self.assertEqual(
            expected - handled - {events.SELFTEST_PROGRESS}, set(),
            "registered kinds with no dispatcher branch")

    def test_the_ui_set_extends_rather_than_shadows(self):
        self.assertEqual(
            TranscriberApp._UI_EVENT_KINDS & events.EVENT_KINDS, set())


if __name__ == "__main__":
    unittest.main()
