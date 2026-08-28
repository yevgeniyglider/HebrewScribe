"""The settings module: defaults, unknown-key round-trip, both migrations."""

import json

import pytest

from hebrewscribe.core import settings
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
        from hebrewscribe.core.models import (FASTER_WHISPER_MODELS, KNOWN_MODELS,
                                         RECOMMENDED_MODEL, friendly_label)
        config = {"last_model_he": "★ ivrit-ai large-v3 [local] — Hebrew · 3.1 GB"}
        self._migrate(config)
        assert config.get("last_model_he", "") == ""
        # What _on_language_changed falls through to: the recommendation, which
        # must name a model the app actually offers.
        labels = [friendly_label(repo, "hub") for repo in FASTER_WHISPER_MODELS]
        picked = [lbl for lbl in labels if RECOMMENDED_MODEL["he"] in lbl]
        assert len(picked) == 1
        assert KNOWN_MODELS["ivrit-ai/whisper-large-v3-turbo-ct2"][
            "friendly"] in picked[0]


class TestLabelToSpecMigration:
    """Version 2: cached labels become model specs."""

    def _migrate(self, config):
        return migrate_model_policy(config)

    def test_a_hub_label_becomes_its_repository_id(self):
        from hebrewscribe.core.models import friendly_label
        label = friendly_label("Systran/faster-distil-whisper-large-v3", "hub")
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
        (model_dir / "model.bin").write_bytes(b"x" * 1024)
        (model_dir / "config.json").write_text("{}", encoding="utf-8")
        from hebrewscribe.core.models import detect_faster_whisper_local_models
        detected = dict(detect_faster_whisper_local_models([str(tmp_path)]))
        label = next((l for l in detected if "my-custom-model" in l), None)
        assert label, detected
        config = {"model_policy_version": 1,
                  "extra_model_roots": [str(tmp_path)],
                  "last_model_he": label}
        assert self._migrate(config) is True
        assert config["last_model_he"] == detected[label]

    def test_an_unresolvable_label_is_left_in_place(self):
        """The selection ladder falls through to the recommendation for a
        value it cannot interpret — leaving it is the safe conversion."""
        config = {"model_policy_version": 1,
                  "last_model_he": "some model from a version yet to come"}
        assert self._migrate(config) is True
        assert config["last_model_he"] ==             "some model from a version yet to come"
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
