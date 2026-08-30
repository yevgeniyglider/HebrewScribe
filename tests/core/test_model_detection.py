"""Tests for model detection and cache directory logic."""

import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from tests.helpers import NEEDS_SYMLINKS, SYMLINKS_AVAILABLE

from hebrewscribe.core.models import (
    MIN_MODEL_BIN_BYTES,
    _looks_like_ct2_model_dir, detect_openai_cached_models,
    detect_faster_whisper_local_models, dir_size_bytes, dir_size_gb,
    format_gb, get_cache_dirs, model_lang, superseded_by,
    FASTER_WHISPER_MODELS, KNOWN_MODELS, MODEL_SIZES, RECOMMENDED_MODEL,
    SUPERSEDED_MODELS, faster_whisper_repo, OPENAI_MODELS,
)
from hebrewscribe.core.utils import is_package_available


HEBREW_MODEL = "ivrit-ai/whisper-large-v3-turbo-ct2"


class TestHebrewModelPolicy(unittest.TestCase):
    """Hebrew has exactly one model, and it is the turbo build."""

    def test_hebrew_model_is_offered(self):
        self.assertIn(HEBREW_MODEL, FASTER_WHISPER_MODELS)

    def test_repo_id_and_directory_name_agree(self):
        """A hub download and a hand-placed directory must answer the same."""
        for raw in (HEBREW_MODEL, "whisper-large-v3-turbo-ct2"):
            self.assertEqual(KNOWN_MODELS[raw]["friendly"],
                             "ivrit-ai turbo v3", raw)
            self.assertEqual(model_lang(raw), "he", raw)
        self.assertEqual(MODEL_SIZES["ivrit-ai turbo v3"], "1.6 GB")

    def test_superseded_model_is_not_offered(self):
        for old in SUPERSEDED_MODELS:
            self.assertNotIn(old, FASTER_WHISPER_MODELS, old)

    def test_superseded_model_is_still_recognised(self):
        """A copy already on disk keeps its name and size, never a bare path."""
        for old in SUPERSEDED_MODELS:
            self.assertIn(old, KNOWN_MODELS, old)
            friendly = KNOWN_MODELS[old]["friendly"]
            self.assertIn(friendly, MODEL_SIZES, old)

    def test_superseded_models_point_at_an_offered_replacement(self):
        for old, new in SUPERSEDED_MODELS.items():
            self.assertIn(new, FASTER_WHISPER_MODELS, old)

    def test_superseded_by_reverses_the_mapping(self):
        self.assertEqual(sorted(superseded_by(HEBREW_MODEL)),
                         sorted(SUPERSEDED_MODELS))
        self.assertEqual(superseded_by("Systran/faster-whisper-large-v3"), [])

    def test_every_recommendation_resolves_to_an_offered_model(self):
        """Stops the offer list and the recommendation drifting apart."""
        for lang, spec in RECOMMENDED_MODEL.items():
            self.assertIn(spec, FASTER_WHISPER_MODELS, lang)
            self.assertIn(spec, KNOWN_MODELS, lang)

    def test_no_friendly_name_contains_another(self):
        """The model list matches names as substrings of a rendered label
        when it deduplicates entries and re-picks a selection.

        An overlapping pair would make the answer depend on dict order, so the
        names must stay mutually exclusive.
        """
        names = sorted({info["friendly"] for info in KNOWN_MODELS.values()})
        for name in names:
            for other in names:
                if name != other:
                    self.assertNotIn(name, other, f"{name!r} inside {other!r}")


class TestSizeFormatting(unittest.TestCase):
    """One convention: decimal GB, so a table entry and a measured folder agree."""

    def test_format_gb_is_decimal(self):
        # The measured download sizes of the two Hebrew models.
        self.assertEqual(format_gb(1_617_880_000), "1.6 GB")
        self.assertEqual(format_gb(3_087_280_000), "3.1 GB")

    def test_measured_folder_matches_the_table(self):
        self.assertEqual(format_gb(1_617_880_000),
                         MODEL_SIZES["ivrit-ai turbo v3"])
        self.assertEqual(format_gb(3_087_280_000),
                         MODEL_SIZES["ivrit-ai large-v3"])

    def test_dir_size_bytes_sums_files_recursively(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "a.bin").write_bytes(b"x" * 1000)
            (root / "sub").mkdir()
            (root / "sub" / "b.bin").write_bytes(b"x" * 2000)
            self.assertEqual(dir_size_bytes(root), 3000)

    def test_dir_size_bytes_on_a_missing_path_is_zero(self):
        """rglob over a missing directory yields nothing rather than raising."""
        self.assertEqual(dir_size_bytes(Path("/nonexistent/path")), 0)

    @unittest.skipUnless(SYMLINKS_AVAILABLE, NEEDS_SYMLINKS)
    def test_dir_size_bytes_counts_shared_bytes_once(self):
        """A HuggingFace repo reaches the same bytes as a blob and as a link."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            blobs = root / "blobs"
            snapshot = root / "snapshots" / "abc123"
            blobs.mkdir()
            snapshot.mkdir(parents=True)
            blob = blobs / "deadbeef"
            blob.write_bytes(b"x" * 5000)
            (snapshot / "model.bin").symlink_to(blob)
            # The whole repo: one file, reached twice.
            self.assertEqual(dir_size_bytes(root), 5000)
            # The snapshot alone: the link must still report the real size.
            self.assertEqual(dir_size_bytes(snapshot), 5000)

    @unittest.skipUnless(SYMLINKS_AVAILABLE, NEEDS_SYMLINKS)
    def test_dir_size_bytes_skips_a_broken_link(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "real.bin").write_bytes(b"x" * 100)
            (root / "dangling").symlink_to(root / "gone")
            self.assertEqual(dir_size_bytes(root), 100)

    def test_dir_size_bytes_counts_files_with_no_inode(self):
        """A stat that could not open the file reports inode 0.

        Zero identifies no file, so two such files must not collapse into one.
        """
        real_stat = Path.stat

        class _NoInode:
            def __init__(self, info):
                self._info = info
                self.st_ino = 0

            def __getattr__(self, name):
                return getattr(self._info, name)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "a.bin").write_bytes(b"x" * 1000)
            (root / "b.bin").write_bytes(b"x" * 1000)
            with patch.object(Path, "stat",
                              lambda self, **kw: _NoInode(real_stat(self))):
                self.assertEqual(dir_size_bytes(root), 2000)

    def test_dir_size_gb_ignores_trivial_folders(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "tiny.bin").write_bytes(b"x" * 1024)
            self.assertIsNone(dir_size_gb(root))


class TestLooksLikeCt2ModelDir(unittest.TestCase):
    """A directory counts as a model when it could actually be loaded.

    The weight file's size is part of that. An interrupted download leaves
    a short model.bin beside a complete config, and calling that a model
    offered it in the list — starred, marked ready, and stating the full
    catalogue size — for a load that could only fail.
    """

    @staticmethod
    def _weights(directory):
        """A model.bin big enough to be a model."""
        (directory / "model.bin").write_bytes(
            b"\x00" * (MIN_MODEL_BIN_BYTES + 1))

    def test_valid_model_dir_with_config(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir) / "model"
            d.mkdir()
            self._weights(d)
            (d / "config.json").write_text("{}")
            self.assertTrue(_looks_like_ct2_model_dir(d))

    def test_valid_model_dir_with_tokenizer(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir) / "model"
            d.mkdir()
            self._weights(d)
            (d / "tokenizer.json").write_text("{}")
            self.assertTrue(_looks_like_ct2_model_dir(d))

    def test_a_half_written_weight_file_is_not_a_model(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir) / "model"
            d.mkdir()
            (d / "model.bin").write_bytes(b"\x00" * 100)
            (d / "config.json").write_text("{}")
            self.assertFalse(_looks_like_ct2_model_dir(d))

    def test_an_empty_weight_file_is_not_a_model(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir) / "model"
            d.mkdir()
            (d / "model.bin").write_bytes(b"")
            (d / "config.json").write_text("{}")
            self.assertFalse(_looks_like_ct2_model_dir(d))

    def test_missing_model_bin(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir) / "model"
            d.mkdir()
            (d / "config.json").write_text("{}")
            self.assertFalse(_looks_like_ct2_model_dir(d))

    def test_missing_config_and_tokenizer(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir) / "model"
            d.mkdir()
            self._weights(d)
            self.assertFalse(_looks_like_ct2_model_dir(d))

    def test_file_not_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            f = Path(tmpdir) / "model.bin"
            f.write_bytes(b"fake")
            self.assertFalse(_looks_like_ct2_model_dir(f))

    def test_nonexistent_path(self):
        self.assertFalse(_looks_like_ct2_model_dir(Path("/nonexistent/path")))


class TestDetectOpenaiCachedModels(unittest.TestCase):
    def test_finds_cached_pt_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = Path(tmpdir)
            (cache / "tiny.pt").write_bytes(b"fake")
            (cache / "base.pt").write_bytes(b"fake")
            # Patch the env to point to our temp cache
            old_env = os.environ.get("WHISPER_CACHE_DIR")
            os.environ["WHISPER_CACHE_DIR"] = str(cache)
            try:
                result = detect_openai_cached_models()
                self.assertIn("tiny", result)
                self.assertIn("base", result)
            finally:
                if old_env is None:
                    os.environ.pop("WHISPER_CACHE_DIR", None)
                else:
                    os.environ["WHISPER_CACHE_DIR"] = old_env

    def test_empty_cache_returns_empty(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            old_env = os.environ.get("WHISPER_CACHE_DIR")
            os.environ["WHISPER_CACHE_DIR"] = str(tmpdir)
            try:
                result = detect_openai_cached_models()
                # May contain models from default ~/.cache/whisper if it exists,
                # but at minimum should not crash
                self.assertIsInstance(result, list)
            finally:
                if old_env is None:
                    os.environ.pop("WHISPER_CACHE_DIR", None)
                else:
                    os.environ["WHISPER_CACHE_DIR"] = old_env


class TestDetectFasterWhisperLocalModels(unittest.TestCase):
    def test_finds_model_in_extra_roots(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir) / "my-model"
            model_dir.mkdir()
            (model_dir / "model.bin").write_bytes(
                b"0" * (MIN_MODEL_BIN_BYTES + 1))
            (model_dir / "config.json").write_text("{}")
            result = detect_faster_whisper_local_models([str(model_dir)])
            names = [r[0] for r in result]
            self.assertIn("my-model", names)

    def test_finds_model_as_child_of_root(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            model_dir = root / "whisper-large-v3"
            model_dir.mkdir()
            (model_dir / "model.bin").write_bytes(
                b"0" * (MIN_MODEL_BIN_BYTES + 1))
            (model_dir / "config.json").write_text("{}")
            result = detect_faster_whisper_local_models([str(root)])
            names = [r[0] for r in result]
            self.assertIn("whisper-large-v3", names)

    def test_finds_huggingface_snapshot_model(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            model_dir = root / "models--Systran--faster-whisper-large-v3" / "snapshots" / "abc123"
            model_dir.mkdir(parents=True)
            (model_dir / "model.bin").write_bytes(
                b"0" * (MIN_MODEL_BIN_BYTES + 1))
            (model_dir / "config.json").write_text("{}")
            result = detect_faster_whisper_local_models([str(root)])
            names = [r[0] for r in result]
            # A hub-cached copy is identified by its repository id.
            self.assertIn("Systran/faster-whisper-large-v3", names)

    def test_empty_root_returns_empty(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result = detect_faster_whisper_local_models([str(tmpdir)])
            # Should be a list (might have models from system cache dirs)
            self.assertIsInstance(result, list)

    def test_nonexistent_root_does_not_crash(self):
        result = detect_faster_whisper_local_models(["/nonexistent/model/path"])
        self.assertIsInstance(result, list)

    def test_deduplication(self):
        """Same model dir referenced via two roots should appear only once."""
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir) / "model"
            model_dir.mkdir()
            (model_dir / "model.bin").write_bytes(
                b"0" * (MIN_MODEL_BIN_BYTES + 1))
            (model_dir / "config.json").write_text("{}")
            result = detect_faster_whisper_local_models([str(model_dir), str(model_dir)])
            paths = [r[1] for r in result]
            model_resolved = str(model_dir.resolve())
            self.assertEqual(paths.count(model_resolved), 1)


class TestModelLang(unittest.TestCase):
    """Language affinity is read off the model's identity, never a label."""

    def test_a_curated_repository_id(self):
        self.assertEqual(model_lang(HEBREW_MODEL), "he")

    def test_a_directory_name_variant(self):
        self.assertEqual(model_lang("whisper-large-v3-turbo-ct2"), "he")

    def test_an_uncurated_repository_keeps_its_org_signal(self):
        """The org segment is part of the identity: a community build
        under a language-specific org groups with that language."""
        self.assertEqual(model_lang("ivrit-ai/some-community-build"), "he")

    def test_an_english_only_suffix(self):
        self.assertEqual(model_lang("tiny.en"), "en")

    def test_a_multilingual_model(self):
        self.assertIsNone(model_lang("Systran/faster-whisper-large-v3"))
        self.assertIsNone(model_lang("large"))


class TestGetCacheDirs(unittest.TestCase):
    def test_returns_list_of_paths(self):
        result = get_cache_dirs()
        self.assertIsInstance(result, list)
        for item in result:
            self.assertIsInstance(item, Path)

    def test_no_duplicates(self):
        result = get_cache_dirs()
        lowered = [str(p).lower() for p in result]
        self.assertEqual(len(lowered), len(set(lowered)))

    def test_includes_default_whisper_cache(self):
        result = get_cache_dirs()
        default = Path.home() / ".cache" / "whisper"
        self.assertIn(default, result)

    def test_includes_the_hub_cache_environment_variables(self):
        """These roots are also the ones a damaged model may be cleared from.

        A model cached only under HF_HUB_CACHE must still be recognised, so
        that recovery stays available to those installations.
        """
        for env_name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
            with self.subTest(env=env_name):
                with patch.dict(os.environ, {env_name: "/tmp/hs-hub-cache"},
                                clear=False):
                    self.assertIn(Path("/tmp/hs-hub-cache"), get_cache_dirs())

    def test_hub_cache_root_restores_recovery_for_a_local_path(self):
        """A local path under HF_HUB_CACHE resolves to its repository directory."""
        from hebrewscribe.core.worker import _find_hf_cache_dir
        with tempfile.TemporaryDirectory() as hub:
            snap = Path(hub) / "models--org--name" / "snapshots" / "abc123"
            snap.mkdir(parents=True)
            with patch.dict(os.environ, {"HF_HUB_CACHE": hub}, clear=False):
                result = _find_hf_cache_dir(str(snap))
            self.assertIsNotNone(result)
            self.assertEqual(result.name, "models--org--name")


class TestFasterWhisperRepo(unittest.TestCase):
    """Dictation transcribes with faster-whisper whichever engine the model
    list was built for, so a short size name has to be resolved to the
    repository faster-whisper fetches before anything can say what will be
    downloaded, or whether it is already here."""

    def _table(self, mapping):
        stub = types.ModuleType("faster_whisper.utils")
        stub._MODELS = mapping
        return patch.dict("sys.modules", {"faster_whisper.utils": stub})

    def test_a_short_size_name_resolves_to_a_repository(self):
        with self._table({"large": "Systran/faster-whisper-large-v3"}):
            self.assertEqual(faster_whisper_repo("large"),
                             "Systran/faster-whisper-large-v3")

    def test_a_repository_id_is_left_alone(self):
        with self._table({"large": "Systran/faster-whisper-large-v3"}):
            self.assertEqual(faster_whisper_repo(HEBREW_MODEL), HEBREW_MODEL)

    def test_a_folder_is_left_alone(self):
        folder = os.path.join("models", "whisper-large-v3-turbo-ct2")
        with self._table({}):
            self.assertEqual(faster_whisper_repo(folder), folder)

    def test_a_name_faster_whisper_does_not_know_is_left_alone(self):
        with self._table({}):
            self.assertEqual(faster_whisper_repo("no-such-model"),
                             "no-such-model")

    @unittest.skipUnless(is_package_available("faster_whisper"),
                         "faster-whisper is an optional dependency")
    def test_every_openai_name_names_a_repository(self):
        """The openai-whisper engine offers exactly the size names
        faster-whisper accepts, so dictation can resolve all of them."""
        for name in OPENAI_MODELS:
            with self.subTest(model=name):
                self.assertIn("/", faster_whisper_repo(name))


if __name__ == "__main__":
    unittest.main()
