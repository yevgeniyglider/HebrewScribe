"""The core package is headless.

No module under hebrewscribe/core may import tkinter or anything from
hebrewscribe.ui — anywhere in the file, function bodies included. Checked
statically over every file, then proven at runtime by importing each module
in a subprocess with tkinter poisoned.
"""

import ast
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent.parent
CORE_DIR = REPO_ROOT / "hebrewscribe" / "core"
CORE_FILES = sorted(CORE_DIR.glob("*.py"))


def _module_name(path: Path) -> str:
    if path.name == "__init__.py":
        return "hebrewscribe.core"
    return f"hebrewscribe.core.{path.stem}"


def _forbidden_imports(tree: ast.AST):
    """Every import in *tree* that reaches tkinter or the ui package."""
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root == "tkinter" or alias.name == "hebrewscribe.ui" \
                        or alias.name.startswith("hebrewscribe.ui."):
                    bad.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            root = module.split(".")[0]
            if node.level == 0:
                if root == "tkinter" or module == "hebrewscribe.ui" \
                        or module.startswith("hebrewscribe.ui."):
                    bad.append((node.lineno, module))
            else:
                # A relative import can only reach the ui package by naming it.
                if root == "ui":
                    bad.append((node.lineno, "." * node.level + module))
    return bad


class TestCoreIsHeadless(unittest.TestCase):

    def test_core_files_found(self):
        self.assertTrue(CORE_FILES, f"no python files under {CORE_DIR}")

    def test_no_tkinter_or_ui_import_anywhere(self):
        for path in CORE_FILES:
            with self.subTest(module=path.name):
                tree = ast.parse(path.read_text(encoding="utf-8"))
                bad = _forbidden_imports(tree)
                self.assertEqual(
                    bad, [],
                    f"{path.name} imports the GUI layer: {bad}")

    def test_every_core_module_imports_with_tkinter_poisoned(self):
        for path in CORE_FILES:
            module = _module_name(path)
            with self.subTest(module=module):
                code = (
                    "import sys\n"
                    "sys.modules['tkinter'] = None\n"
                    f"import {module}\n"
                )
                result = subprocess.run(
                    [sys.executable, "-c", code],
                    capture_output=True, text=True, cwd=REPO_ROOT,
                    timeout=60)
                self.assertEqual(
                    result.returncode, 0,
                    f"{module} does not import headless:\n{result.stderr}")


if __name__ == "__main__":
    unittest.main()
