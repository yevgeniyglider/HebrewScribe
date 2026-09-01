"""The event registry and the code that posts through it stay in step.

Statically: every event kind posted anywhere under hebrewscribe/core must be
a string literal registered in core/events.py, and every registered kind must
be posted somewhere — a stale registry entry is drift in the other direction.
Runtime enforcement of payload keys lives in the test suite's mock host.
"""

import ast
import unittest
from pathlib import Path

from hebrewscribe.core import events

REPO_ROOT = Path(__file__).parent.parent.parent
CORE_DIR = REPO_ROOT / "hebrewscribe" / "core"

# The recorder posts through its event callback rather than a host, so both
# spellings are scanned.
_POSTING_CALLS = {"post_event", "_event"}


def _posted_kinds():
    """(kind, file, lineno) for every posting call under core/.

    A posting call whose kind is not a string literal is returned as
    ``(None, file, lineno)`` — the registry cannot vouch for it, so the test
    fails on it.
    """
    posted = []
    for path in sorted(CORE_DIR.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else (
                fn.id if isinstance(fn, ast.Name) else "")
            if name not in _POSTING_CALLS:
                continue
            kind = None
            if node.args and isinstance(node.args[0], ast.Constant) \
                    and isinstance(node.args[0].value, str):
                kind = node.args[0].value
            for kw in node.keywords:
                if kw.arg == "kind":
                    if isinstance(kw.value, ast.Constant) \
                            and isinstance(kw.value.value, str):
                        kind = kw.value.value
            # A protocol declaration (`def post_event(...) -> None: ...`)
            # is not a call; calls with no kind argument at all do not occur.
            if not node.args and not node.keywords:
                continue
            posted.append((kind, path.name, node.lineno))
    return posted


# Collected once: both tests below walk the same files.
_POSTED = _posted_kinds()


class TestEventRegistry(unittest.TestCase):

    def test_every_posted_kind_is_a_registered_literal(self):
        for kind, fname, lineno in _POSTED:
            with self.subTest(site=f"{fname}:{lineno}"):
                self.assertIsNotNone(
                    kind, "event kind is not a string literal — the registry "
                          "cannot vouch for it")
                self.assertIn(kind, events.EVENT_KINDS)

    def test_every_registered_kind_is_posted(self):
        posted = {k for k, _, _ in _POSTED if k}
        stale = events.EVENT_KINDS - posted
        self.assertEqual(
            stale, set(),
            "registered but never posted from core — remove or wire up")

    def test_optional_keys_only_extend_registered_kinds(self):
        self.assertEqual(set(events.OPTIONAL_KEYS) - events.EVENT_KINDS,
                         set())


if __name__ == "__main__":
    unittest.main()
