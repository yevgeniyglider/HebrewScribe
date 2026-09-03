"""The engine registry is the one place that knows which engine is which.

Every consumer resolves an engine's name through the registry and reads
what it needs off the record. Two rules are enforced statically: no module
outside the registry names an engine, and nothing holds a private copy of
the registry. The rest is driven: a pretend engine registered with one
patch reaches the worker, the computer check and the terminal command.
"""

import ast
import subprocess
import sys
import tempfile
import unittest
from dataclasses import fields
from pathlib import Path
from unittest.mock import patch

from hebrewscribe.core import engines
from hebrewscribe.core.utils import LANGUAGE_OPTIONS
from hebrewscribe.core.worker import (
    RunOptions, _validate_opts, run_selftest, run_transcription_worker,
)
from tests.helpers import MockApp, pretend_engine, write_wav

REPO_ROOT = Path(__file__).parent.parent.parent
PACKAGE = REPO_ROOT / "hebrewscribe"
REGISTRY = PACKAGE / "core" / "engines.py"
CONSUMERS = sorted(p for p in PACKAGE.rglob("*.py") if p != REGISTRY)

# Sites allowed to name an engine outside the registry, as (path, name)
# pairs with the path relative to the repository root and written with
# forward slashes. Empty: every consumer reads the name off the record.
_NAMED_ON_PURPOSE = frozenset()


def _tree(path):
    return ast.parse(path.read_text(encoding="utf-8"))


def _relative(path):
    return path.relative_to(REPO_ROOT).as_posix()


def _run_options(tmpdir, backend):
    return RunOptions(
        backend=backend, model_spec="m", output_dir=tmpdir, language="en",
        task="transcribe", device="cpu", compute_type="int8", beam_size=1,
        vad_filter=False, condition_on_previous_text=False, batch_size=0,
        formats=["txt"])


class TestNoModuleNamesAnEngine(unittest.TestCase):
    """Naming an engine outside the registry is a branch waiting to drift."""

    def test_every_engine_name_appears_only_in_the_registry(self):
        names = set(engines.engine_names())
        strays = []
        for path in CONSUMERS:
            rel = _relative(path)
            for node in ast.walk(_tree(path)):
                if isinstance(node, ast.Constant) \
                        and isinstance(node.value, str) \
                        and node.value in names \
                        and (rel, node.value) not in _NAMED_ON_PURPOSE:
                    strays.append(f"  {rel}:{node.lineno}: {node.value!r}")
        self.assertEqual(strays, [], "\n".join([
            "An engine name appeared in a new place. Either route the "
            "decision through the engine record",
            "(hebrewscribe/core/engines.py) or add the (path, name) pair to "
            "_NAMED_ON_PURPOSE in this test:",
            *strays]))


class TestNothingHoldsACopyOfTheRegistry(unittest.TestCase):
    """ENGINES is read through the module attribute at call time, so that
    one patch of it reaches every consumer."""

    @staticmethod
    def _mentions_engines(node):
        return any(
            (isinstance(n, ast.Name) and n.id == "ENGINES")
            or (isinstance(n, ast.Attribute) and n.attr == "ENGINES")
            for n in ast.walk(node))

    @staticmethod
    def _is_the_definition(stmt):
        if isinstance(stmt, ast.AnnAssign):
            return isinstance(stmt.target, ast.Name) \
                and stmt.target.id == "ENGINES"
        if isinstance(stmt, ast.Assign):
            return any(isinstance(t, ast.Name) and t.id == "ENGINES"
                       for t in stmt.targets)
        return False

    def _static_reads(self, path):
        """Lines where ENGINES is read outside a function body: at module
        level, in a class body, or in a default argument."""
        offenders = []

        def scan(statements, in_registry):
            for stmt in statements:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    defaults = [*stmt.args.defaults, *stmt.args.kw_defaults]
                    if any(d is not None and self._mentions_engines(d)
                           for d in defaults):
                        offenders.append(stmt.lineno)
                    continue
                if isinstance(stmt, ast.ClassDef):
                    scan(stmt.body, in_registry)
                    continue
                if in_registry and self._is_the_definition(stmt):
                    continue
                if self._mentions_engines(stmt):
                    offenders.append(stmt.lineno)

        scan(_tree(path).body, path == REGISTRY)
        return offenders

    def test_engines_is_never_imported_by_name(self):
        for path in CONSUMERS:
            for node in ast.walk(_tree(path)):
                if isinstance(node, ast.ImportFrom) \
                        and node.module == "hebrewscribe.core.engines":
                    self.assertNotIn(
                        "ENGINES", [a.name for a in node.names],
                        f"{_relative(path)}:{node.lineno} binds ENGINES at "
                        "import; read engines.ENGINES at call time instead")

    def test_engines_is_read_only_inside_function_bodies(self):
        for path in [REGISTRY, *CONSUMERS]:
            with self.subTest(module=_relative(path)):
                self.assertEqual(
                    self._static_reads(path), [],
                    "ENGINES is held outside a function body; a private "
                    "copy would not see a registered engine")


class TestEveryEngineDeclaresTheWholeContract(unittest.TestCase):

    def test_each_record_is_complete(self):
        option_names = {f.name for f in fields(RunOptions)}
        for engine in engines.ENGINES:
            with self.subTest(engine=engine.name):
                self.assertTrue(engine.name)
                self.assertTrue(engine.package)
                self.assertTrue(engine.selftest_model)
                self.assertIsInstance(engine.hub_models, tuple)
                self.assertTrue(engine.hub_models)
                for language in LANGUAGE_OPTIONS:
                    self.assertTrue(engine.default_model(language))
                self.assertTrue(callable(engine.detect_local_models))
                self.assertTrue(callable(engine.load))
                self.assertTrue(callable(engine.transcribe))
                self.assertTrue(engine.reads)
                self.assertLessEqual(engine.reads, option_names)
                for flag in ("may_use_mps", "keeps_hub_cache",
                             "needs_ffmpeg_on_path"):
                    self.assertIsInstance(getattr(engine, flag), bool)
                self.assertIs(engines.engine_named(engine.name), engine)

    def test_names_are_unique(self):
        names = engines.engine_names()
        self.assertEqual(len(names), len(set(names)))

    def test_the_recommended_engine_comes_first(self):
        self.assertEqual(engines.ENGINES[0].name, "faster-whisper")

    def test_the_installed_subset_keeps_registry_order(self):
        with patch("hebrewscribe.core.engines.is_package_installed",
                   return_value=True):
            installed = [e.name for e in engines.installed_engines()]
        self.assertEqual(installed, engines.engine_names())

    def test_an_unknown_name_is_refused_in_one_place(self):
        with self.assertRaises(ValueError) as here:
            engines.engine_named("bogus")
        self.assertIn("Unknown backend 'bogus'", str(here.exception))
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(ValueError) as worker:
                _validate_opts(_run_options(tmpdir, "bogus"))
        self.assertEqual(str(worker.exception), str(here.exception))

    def test_a_package_name_is_not_an_engine_name(self):
        with self.assertRaises(ValueError):
            engines.engine_named("faster_whisper")


class TestTheRegistryImportsNothingByAName(unittest.TestCase):
    """The application registers only its built-in engines. A name from the
    settings is looked up in the tuple; it never decides what is imported."""

    def test_the_registry_locates_packages_and_never_imports_them(self):
        tree = _tree(REGISTRY)
        called = {node.func.attr if isinstance(node.func, ast.Attribute)
                  else getattr(node.func, "id", "")
                  for node in ast.walk(tree) if isinstance(node, ast.Call)}
        self.assertIn("is_package_installed", called)
        self.assertNotIn("is_package_available", called)
        self.assertNotIn("import_module", called)
        self.assertNotIn("__import__", called)

    def test_the_computer_check_imports_nothing_for_an_unknown_name(self):
        # The worker's own view of importlib is replaced, not the module
        # every other import goes through.
        with patch("hebrewscribe.core.worker.ffmpeg_available",
                   return_value=True), \
             patch("hebrewscribe.core.worker.importlib") as imp:
            result = run_selftest(MockApp(), "bogus", "cpu", "int8")
        imp.import_module.assert_not_called()
        self.assertFalse(result.passed)
        self.assertEqual(result.checks[-1].code, "error")
        self.assertIn("Unknown backend 'bogus'",
                      result.checks[-1].params["error"])

    def test_the_registry_answers_with_every_engine_absent(self):
        code = (
            "import sys\n"
            "for m in ('faster_whisper', 'whisper', 'torch', 'numpy',\n"
            "          'tkinter'):\n"
            "    sys.modules[m] = None\n"
            "from hebrewscribe.core import engines\n"
            "assert engines.engine_names() == "
            "['faster-whisper', 'openai-whisper'], engines.engine_names()\n"
            "assert engines.installed_engines() == [], "
            "engines.installed_engines()\n"
            "assert engines.engine_named('openai-whisper').package == "
            "'whisper'\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True, text=True, cwd=REPO_ROOT, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)


class TestAPretendEngineReachesEveryConsumer(unittest.TestCase):
    """One patch registers an engine; nothing downstream names one."""

    def test_the_worker_loads_and_transcribes_with_it(self):
        engine, calls = pretend_engine()
        with tempfile.TemporaryDirectory() as tmpdir:
            wav = write_wav(Path(tmpdir) / "clip.wav")
            app = MockApp(files=[str(wav)])
            with patch.object(engines, "ENGINES", (engine,)), \
                 patch("hebrewscribe.core.worker.probe_duration_seconds",
                       return_value=1.0):
                run_transcription_worker(app, _run_options(tmpdir, "pretend"))
            kinds = [e[0] for e in app.events]
            self.assertIn("file_finished", kinds)
            self.assertNotIn("file_failed", kinds)
            self.assertNotIn("failed", kinds)
            self.assertEqual(calls, [("load", "m"), ("transcribe", str(wav))])
            self.assertIn("pretend text",
                          (Path(tmpdir) / "clip.txt").read_text("utf-8"))

    def test_the_computer_check_runs_through_it(self):
        engine, calls = pretend_engine()
        with patch.object(engines, "ENGINES", (engine,)), \
             patch("hebrewscribe.core.worker.ffmpeg_available",
                   return_value=True):
            result = run_selftest(MockApp(), "pretend", "cpu", "int8")
        codes = [(c.code, c.params) for c in result.checks]
        self.assertIn(("backend_ok", {"backend": "pretend"}), codes)
        self.assertIn("transcribed", [c.code for c in result.checks])
        self.assertEqual(calls[0], ("load", "pretend/tiny"))
        self.assertEqual(calls[1][0], "transcribe")

    def test_the_terminal_command_takes_it_when_it_is_installed(self):
        from hebrewscribe import cli
        engine, _ = pretend_engine()
        with patch.object(engines, "ENGINES", (engine,)):
            self.assertEqual(cli._backend_or_exit(), "pretend")
            self.assertEqual(cli._default_model("he", "pretend"),
                             "pretend/model")


if __name__ == "__main__":
    unittest.main()
