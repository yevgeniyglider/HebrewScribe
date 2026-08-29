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
