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
CORE_FILES = sorted(CORE_DIR.rglob("*.py"))


def _module_name(path: Path) -> str:
    rel = path.relative_to(REPO_ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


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
                # The package can also arrive as a name: from hebrewscribe
                # import ui.
                if module == "hebrewscribe":
                    bad.extend((node.lineno, f"{module}.{a.name}")
                               for a in node.names if a.name == "ui")
            else:
                # A relative import reaches the ui package either by naming
                # it in the module path or by importing it as a name.
                if root == "ui":
                    bad.append((node.lineno, "." * node.level + module))
                elif not module:
                    bad.extend((node.lineno, "." * node.level + a.name)
                               for a in node.names if a.name == "ui")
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
        # One child process imports every module in turn: the poisoned
        # tkinter persists for its whole lifetime, so a module-scope
        # tkinter touch still fails at first import, attributed by name.
        modules = [_module_name(path) for path in CORE_FILES]
        code = (
            "import importlib\n"
            "import sys\n"
            "import traceback\n"
            "sys.modules['tkinter'] = None\n"
            "failed = False\n"
            "for module in sys.argv[1:]:\n"
            "    try:\n"
            "        importlib.import_module(module)\n"
            "    except Exception:\n"
            "        failed = True\n"
            "        print(f'{module} does not import headless:',\n"
            "              file=sys.stderr)\n"
            "        traceback.print_exc()\n"
            "sys.exit(1 if failed else 0)\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code, *modules],
            capture_output=True, text=True, cwd=REPO_ROOT, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)


class TestTheApiImportsLight(unittest.TestCase):

    def test_the_curated_api_needs_no_gui_and_no_heavy_engine(self):
        """`from hebrewscribe.core import ...` must work with tkinter
        poisoned and cost neither numpy nor torch — a consumer reaches the
        whole API surface before deciding what to run."""
        code = (
            "import sys\n"
            "sys.modules['tkinter'] = None\n"
            "import hebrewscribe.core as core\n"
            "missing = [n for n in core.__all__ if not hasattr(core, n)]\n"
            "assert not missing, missing\n"
            "heavy = [m for m in ('numpy', 'torch', 'faster_whisper',\n"
            "                     'whisper')\n"
            "         if m in sys.modules]\n"
            "assert not heavy, heavy\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True, text=True, cwd=REPO_ROOT, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_the_cli_imports_with_tkinter_poisoned(self):
        """The terminal path is the shipped headless consumer; importing it
        must not touch the GUI."""
        code = (
            "import sys\n"
            "sys.modules['tkinter'] = None\n"
            "import hebrewscribe.cli\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True, text=True, cwd=REPO_ROOT, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
