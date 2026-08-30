"""The settings module: defaults, unknown-key round-trip, both migrations."""

import json

import pytest

from hebrewscribe.core import settings
from hebrewscribe.core.models import MIN_MODEL_BIN_BYTES
from hebrewscribe.core.settings import (
    CONFIG_DEFAULTS, load_config, migrate_model_policy, save_config,
)


@pytest.fixture
def config_home(tmp_path, monkeypatch):
    """Point both config paths into a scratch directory."""
    new = tmp_path / ".hebrewscribe_config.json"
    old = tmp_path / ".whisper_hebrew_transcriber_config.json"
    monkeypatch.setattr(settings, "CONFIG_PATH", new)
    monkeypatch.setattr(settings, "_OLD_CONFIG_PATH", old)
    return new, old


class TestDefaults:
    def test_a_fresh_install_gets_the_defaults(self, config_home):
        config = load_config()
        for key, value in CONFIG_DEFAULTS.items():
            assert config[key] == value

    def test_the_defaults_table_is_never_aliased(self, config_home):
        """The table's lists must not be shared into a live config, where a
        mutation would silently edit the defaults for the whole process."""
        config = load_config()
        config["last_formats"].append("json")
        assert CONFIG_DEFAULTS["last_formats"] == ["txt", "srt"]

    def test_an_existing_file_is_returned_as_saved(self, config_home):
        new, _old = config_home
        new.write_text(json.dumps({"last_language": "en",
                                   "model_policy_version": 99}),
                       encoding="utf-8")
        config = load_config()
        assert config["last_language"] == "en"
        # Missing keys stay missing: per-key fallbacks are the reader's job.
        assert "last_beam_size" not in config


class TestUnknownKeysRoundTrip:
    def test_keys_this_module_does_not_know_survive_load_and_save(
            self, config_home):
        new, _old = config_home
        foreign = {
            "prevent_sleep": False,
            "experimental_recording": True,
            "last_model_he": "some label",
            "model_policy_version": 999,
        }
        new.write_text(json.dumps(foreign), encoding="utf-8")
        config = load_config()
        config["last_language"] = "ru"
        save_config(config)
        reloaded = json.loads(new.read_text(encoding="utf-8"))
        for key, value in foreign.items():
            assert reloaded[key] == value
        assert reloaded["last_language"] == "ru"


class TestAValueTheAppCannotUse:
    """A setting the app cannot read must not be able to stop it starting.

    The window builds tk variables straight from these values, and Tk parses
    them itself — so a value it cannot interpret raises before there is a
    window to say anything in. Every key the defaults table names is brought
    back to that key's type on the way in; the recorded value is only ever
    replaced by the default it belongs to.
    """

    @pytest.mark.parametrize("stored", ["", "maybe", "not-a-boolean-at-all",
                                        None, [], {}, 2.5])
    def test_an_unreadable_boolean_falls_back_to_its_default(
            self, config_home, stored):
        new, _old = config_home
        new.write_text(json.dumps({"last_vad_filter": stored}),
                       encoding="utf-8")
        assert load_config()["last_vad_filter"] == \
            CONFIG_DEFAULTS["last_vad_filter"]

    @pytest.mark.parametrize("stored,expected", [
        (True, True), (False, False), ("true", True), ("false", False),
        (1, True), (0, False),
    ])
    def test_a_boolean_the_app_can_read_is_kept(self, config_home,
                                                stored, expected):
        new, _old = config_home
        new.write_text(json.dumps({"last_vad_filter": stored}),
                       encoding="utf-8")
        assert load_config()["last_vad_filter"] is expected

    def test_an_unreadable_number_falls_back_to_its_default(self, config_home):
        new, _old = config_home
        new.write_text(json.dumps({"last_beam_size": "not-a-number",
                                   "last_num_speakers": []}),
                       encoding="utf-8")
        config = load_config()
        assert config["last_beam_size"] == CONFIG_DEFAULTS["last_beam_size"]
        assert config["last_num_speakers"] == \
            CONFIG_DEFAULTS["last_num_speakers"]

    def test_a_number_written_as_text_is_read_as_a_number(self, config_home):
        new, _old = config_home
        new.write_text(json.dumps({"last_beam_size": "3"}), encoding="utf-8")
        assert load_config()["last_beam_size"] == 3

    def test_an_unreadable_list_or_string_falls_back(self, config_home):
        new, _old = config_home
        new.write_text(json.dumps({"last_formats": "txt",
                                   "last_language": 7}), encoding="utf-8")
        config = load_config()
        assert config["last_formats"] == CONFIG_DEFAULTS["last_formats"]
        assert config["last_language"] == CONFIG_DEFAULTS["last_language"]

    def test_a_key_the_table_does_not_name_is_left_alone(self, config_home):
        """Only the keys with a default are coerced. A per-language model
        pick, or anything a later version writes, passes through untouched."""
        new, _old = config_home
        new.write_text(json.dumps({"last_model_he": "some/spec",
                                   "model_policy_version": 999,
                                   "something_later": {"a": 1}}),
                       encoding="utf-8")
        config = load_config()
        assert config["last_model_he"] == "some/spec"
        assert config["something_later"] == {"a": 1}

    def test_the_defaults_list_is_still_never_aliased(self, config_home):
        """A coerced list must be a copy, like a fresh install's is."""
        new, _old = config_home
        new.write_text(json.dumps({"last_formats": "not a list"}),
                       encoding="utf-8")
        config = load_config()
        config["last_formats"].append("json")
        assert CONFIG_DEFAULTS["last_formats"] == ["txt", "srt"]


class TestOldFilenameMigration:
    def test_the_previous_name_is_copied_forward(self, config_home):
        new, old = config_home
        old.write_text(json.dumps({"last_language": "ru"}), encoding="utf-8")
        config = load_config()
        assert config["last_language"] == "ru"
        assert new.exists()

    def test_an_existing_config_outranks_the_old_file(self, config_home):
        new, old = config_home
        new.write_text(json.dumps({"last_language": "en",
                                   "model_policy_version": 99}),
                       encoding="utf-8")
        old.write_text(json.dumps({"last_language": "ru"}), encoding="utf-8")
        assert load_config()["last_language"] == "en"

    def test_a_policy_migration_is_persisted_at_load(self, config_home):
        """The re-resolved model must survive a launch that never saves."""
        new, _old = config_home
        new.write_text(json.dumps({"last_language": "he"}), encoding="utf-8")
        load_config()
        on_disk = json.loads(new.read_text(encoding="utf-8"))
        assert "model_policy_version" in on_disk


# ---------------------------------------------------------------------------
# Model-policy migration: cached per-language model picks must be
# dropped when the chosen model changes, or an existing install never moves.
# ---------------------------------------------------------------------------

class TestMigrateModelPolicy:
    def _migrate(self, config):
        return migrate_model_policy(config)

    def test_clears_a_cached_pick_and_stamps_the_version(self):
        from hebrewscribe.core.models import MODEL_POLICY_VERSION
        config = {"last_model_he": "★ ivrit-ai large-v3 [local] — Hebrew · 3.1 GB"}
        assert self._migrate(config) is True
        assert "last_model_he" not in config
        assert config["model_policy_version"] == MODEL_POLICY_VERSION

    def test_clears_every_language_not_just_hebrew(self):
        config = {
            "last_model_he": "★ ivrit-ai large-v3 [local] — Hebrew · 3.1 GB",
            "last_model_en": "distil-large-v3 [hub] — English · 1.5 GB",
            "last_model_ru": "whisper large-v3 [hub] — Multilingual · 3.1 GB",
        }
        self._migrate(config)
        assert not [k for k in config if k.startswith("last_model_")]

    def test_keeps_a_pick_the_policy_says_nothing_about(self):
        """openai-whisper model names are outside the clearing policy.

        Its labels name none of the models version 1 governs, so the pick
        survives — and version 2 then stores it as its spec, the same model
        under its stable name.
        """
        config = {"last_model_he": "large [local] — Multilingual · 3.1 GB"}
        assert self._migrate(config) is True
        assert config["last_model_he"] == "large"

    def test_is_idempotent(self):
        config = {"last_model_he": "★ ivrit-ai large-v3 [local] — Hebrew · 3.1 GB"}
        assert self._migrate(config) is True
        before = dict(config)
        assert self._migrate(config) is False
        assert config == before

    def test_stamps_a_config_that_has_no_cached_pick(self):
        """A fresh install must not be migrated again on its second launch."""
        config = {"last_language": "he"}
        assert self._migrate(config) is True
        assert self._migrate(config) is False

    def test_touches_nothing_else(self):
        config = {
            "last_model_he": "★ ivrit-ai large-v3 [local] — Hebrew · 3.1 GB",
            "last_language": "he",
            "last_output_dir": "/tmp/out",
            "last_beam_size": 5,
            "download_confirmed_models": ["ivrit-ai/whisper-large-v3-ct2"],
        }
        self._migrate(config)
        assert config["last_language"] == "he"
        assert config["last_output_dir"] == "/tmp/out"
        assert config["last_beam_size"] == 5
        assert config["download_confirmed_models"] == [
            "ivrit-ai/whisper-large-v3-ct2"]

    def test_a_migrated_config_resolves_hebrew_to_the_current_model(self):
        """End to end: the stale label is gone, so the recommendation wins."""
        from hebrewscribe.core.models import (FASTER_WHISPER_MODELS,
                                         RECOMMENDED_MODEL)
        config = {"last_model_he": "★ ivrit-ai large-v3 [local] — Hebrew · 3.1 GB"}
        self._migrate(config)
        assert config.get("last_model_he", "") == ""
        # What _on_language_changed falls through to: the recommendation, which
        # must name a model the app actually offers.
        assert RECOMMENDED_MODEL["he"] == "ivrit-ai/whisper-large-v3-turbo-ct2"
        assert RECOMMENDED_MODEL["he"] in FASTER_WHISPER_MODELS


class TestLabelToSpecMigration:
    """Version 2: cached labels become model specs."""

    def _migrate(self, config):
        return migrate_model_policy(config)

    def test_a_hub_label_becomes_its_repository_id(self):
        label = "★ distil-large-v3 [hub] — English · 1.5 GB"
        config = {"model_policy_version": 1, "last_model_en": label}
        assert self._migrate(config) is True
        assert config["last_model_en"] == "Systran/faster-distil-whisper-large-v3"
        assert config["model_policy_version"] == 2

    def test_a_local_label_of_a_curated_model_keeps_the_repository_id(self):
        """A curated model detected locally converts to its repository id,
        which stays loadable wherever the cache moves."""
        config = {"model_policy_version": 1,
                  "last_model_he": "★ ivrit-ai turbo v3 [local] — Hebrew · 1.6 GB"}
        assert self._migrate(config) is True
        assert config["last_model_he"] == "ivrit-ai/whisper-large-v3-turbo-ct2"

    def test_a_detected_extra_root_label_becomes_its_path(self, tmp_path):
        """A model living in a user-added folder converts to that folder's
        path — the fixture is a real CT2-shaped directory, because detection
        checks the layout, not the name."""
        model_dir = tmp_path / "my-custom-model"
        model_dir.mkdir()
        (model_dir / "model.bin").write_bytes(b"x" * (MIN_MODEL_BIN_BYTES + 1))
        (model_dir / "config.json").write_text("{}", encoding="utf-8")
        from hebrewscribe.core.models import detect_faster_whisper_local_models
        detected = dict(detect_faster_whisper_local_models([str(tmp_path)]))
        assert "my-custom-model" in detected
        config = {"model_policy_version": 1,
                  "extra_model_roots": [str(tmp_path)],
                  "last_model_he": "my-custom-model [local] — Multilingual · 0.0 GB"}
        assert self._migrate(config) is True
        assert config["last_model_he"] == detected["my-custom-model"]

    def test_a_folder_named_like_a_curated_model_converts_to_its_path(
            self, tmp_path):
        """The folder's own name borrows a curated display name; its stored
        label was composed by the fallback grammar, unstarred, so it must
        convert to the folder's path — not collide with the curated entry."""
        model_dir = tmp_path / "distil-large-v3"
        model_dir.mkdir()
        (model_dir / "model.bin").write_bytes(b"x" * (MIN_MODEL_BIN_BYTES + 1))
        (model_dir / "config.json").write_text("{}", encoding="utf-8")
        from hebrewscribe.core.models import detect_faster_whisper_local_models
        detected = dict(detect_faster_whisper_local_models([str(tmp_path)]))
        assert "distil-large-v3" in detected
        config = {"model_policy_version": 1,
                  "extra_model_roots": [str(tmp_path)],
                  "last_model_en": "distil-large-v3 [local] — English · 1.5 GB"}
        assert self._migrate(config) is True
        assert config["last_model_en"] == detected["distil-large-v3"]

    def test_two_copies_composing_one_label_keep_scan_precedence(
            self, tmp_path, monkeypatch):
        """Two folders holding the same model compose the same stored
        label; the first one detection meets is what the label converts
        to, as it always has."""
        monkeypatch.setattr("hebrewscribe.core.models.get_cache_dirs", lambda: [])
        first = tmp_path / "a" / "whisper-large-v3-ct2"
        second = tmp_path / "b" / "whisper-large-v3-ct2"
        for d in (first, second):
            d.mkdir(parents=True)
            (d / "model.bin").write_bytes(b"x" * (MIN_MODEL_BIN_BYTES + 1))
            (d / "config.json").write_text("{}", encoding="utf-8")
        config = {"model_policy_version": 1,
                  "extra_model_roots": [str(tmp_path / "a"),
                                        str(tmp_path / "b")],
                  "last_model_he": "ivrit-ai large-v3 [local] — Hebrew · 3.1 GB"}
        assert self._migrate(config) is True
        assert config["last_model_he"] == str(first.resolve())

    def test_an_unresolvable_label_is_left_in_place(self):
        """The selection ladder falls through to the recommendation for a
        value it cannot interpret — leaving it is the safe conversion."""
        config = {"model_policy_version": 1,
                  "last_model_he": "some model from a version yet to come"}
        assert self._migrate(config) is True
        assert config["last_model_he"] ==             "some model from a version yet to come"
        assert config["model_policy_version"] == 2

    def test_a_label_detection_cannot_see_holds_the_version_back(self,
                                                                 tmp_path):
        """A stored label naming a model that is not there this launch —
        say one on a drive that is not connected — stays a label, and the
        version stays behind it so the conversion is tried again."""
        root = tmp_path / "drive"
        config = {"model_policy_version": 1,
                  "extra_model_roots": [str(root)],
                  "last_model_he": "my-custom-model [local] — Multilingual · 0.0 GB"}
        assert self._migrate(config) is False
        assert config["last_model_he"] == \
            "my-custom-model [local] — Multilingual · 0.0 GB"
        assert config["model_policy_version"] == 1

    def test_a_later_launch_that_sees_the_model_finishes_the_job(self,
                                                                 tmp_path):
        root = tmp_path / "drive"
        config = {"model_policy_version": 1,
                  "extra_model_roots": [str(root)],
                  "last_model_he": "my-custom-model [local] — Multilingual · 0.0 GB"}
        assert self._migrate(config) is False
        model_dir = root / "my-custom-model"
        model_dir.mkdir(parents=True)
        (model_dir / "model.bin").write_bytes(b"x" * (MIN_MODEL_BIN_BYTES + 1))
        (model_dir / "config.json").write_text("{}", encoding="utf-8")
        assert self._migrate(config) is True
        from hebrewscribe.core.models import detect_faster_whisper_local_models
        detected = dict(detect_faster_whisper_local_models([str(root)]))
        assert config["last_model_he"] == detected["my-custom-model"]
        assert config["model_policy_version"] == 2

    def test_a_config_with_no_stored_labels_never_walks_the_disk(
            self, monkeypatch):
        from hebrewscribe.core import models

        def _fail(*args, **kwargs):
            raise AssertionError("local-model detection ran")

        monkeypatch.setattr(models, "detect_faster_whisper_local_models",
                            _fail)
        config = {"model_policy_version": 1,
                  "last_model_he": "ivrit-ai/whisper-large-v3-turbo-ct2"}
        assert self._migrate(config) is True
        assert config["model_policy_version"] == 2

    def test_a_spec_value_is_already_final(self):
        config = {"model_policy_version": 1,
                  "last_model_he": "ivrit-ai/whisper-large-v3-turbo-ct2"}
        self._migrate(config)
        assert config["last_model_he"] == "ivrit-ai/whisper-large-v3-turbo-ct2"
        before = dict(config)
        assert self._migrate(config) is False
        assert config == before

    def test_a_version_zero_config_passes_through_both_stages(self):
        """v0 -> the governed label is cleared by stage one, and what stage
        one keeps is converted by stage two — one call, stamped once."""
        config = {"last_model_he": "★ ivrit-ai large-v3 [local] — Hebrew · 3.1 GB",
                  "last_model_ru": "large [local] — Multilingual · 3.1 GB"}
        assert self._migrate(config) is True
        assert "last_model_he" not in config       # governed: cleared
        assert config["last_model_ru"] == "large"  # openai: converted
        assert config["model_policy_version"] == 2


class TestLegacyLabelGrammar:
    """The migration's frozen replica of the pre-2.4 label grammar.

    These are the strings earlier versions wrote to the config, pinned as
    literals: if a display table ever drifts under the replica, this fails
    and the migration keeps recognising what installs actually stored.
    """

    def test_the_curated_labels_match_what_was_stored(self):
        from hebrewscribe.core.settings import _legacy_label
        assert _legacy_label("ivrit-ai/whisper-large-v3-turbo-ct2", "local") \
            == "★ ivrit-ai turbo v3 [local] — Hebrew · 1.6 GB"
        assert _legacy_label("Systran/faster-distil-whisper-large-v3", "hub") \
            == "★ distil-large-v3 [hub] — English · 1.5 GB"
        assert _legacy_label("Systran/faster-whisper-large-v3", "hub") \
            == "★ whisper large-v3 [hub] — Multilingual · 3.1 GB"

    def test_an_openai_name_and_a_detected_folder(self):
        from hebrewscribe.core.settings import _legacy_label
        assert _legacy_label("large", "local") \
            == "large [local] — Multilingual · 3.1 GB"
        assert _legacy_label("my-custom-model", "local") \
            == "my-custom-model [local] — Multilingual"

    def test_a_folder_named_like_a_curated_model_was_never_starred(self):
        """The old grammar starred only known models, so a folder whose
        own name matches a starred display name was stored plain."""
        from hebrewscribe.core.settings import _legacy_label
        assert _legacy_label("distil-large-v3", "local") \
            == "distil-large-v3 [local] — English · 1.5 GB"

    def test_a_measured_size_joins_a_folder_the_table_does_not_know(
            self, monkeypatch):
        from hebrewscribe.core import models
        from hebrewscribe.core.settings import _legacy_label
        monkeypatch.setattr(models, "dir_size_gb", lambda p: "2.0 GB")
        assert _legacy_label("my-custom-model", "local", "/models/x") \
            == "my-custom-model [local] — Multilingual · 2.0 GB"
