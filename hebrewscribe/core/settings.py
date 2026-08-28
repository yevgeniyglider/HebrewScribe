"""User configuration: the schema, where it lives, and its migrations.

One JSON file holds every persisted preference. This module owns the path,
the fresh-install defaults, and the migrations; the values themselves are a
plain dict, and keys this module does not know about round-trip untouched —
a consumer may keep its own keys (the GUI does) without this module having
to learn them.

``load_config`` runs the migrations, so a caller gets a current config
without asking; a migration that changes anything is persisted immediately,
because the result must survive a launch that never reaches a save.
"""

import logging
import shutil
from pathlib import Path

from hebrewscribe.core.models import KNOWN_MODELS, MODEL_POLICY_VERSION
from hebrewscribe.core.utils import load_json, save_json

logger = logging.getLogger("HebrewScribe")

CONFIG_PATH = Path.home() / ".hebrewscribe_config.json"
_OLD_CONFIG_PATH = Path.home() / ".whisper_hebrew_transcriber_config.json"

# First-run configuration. load_config returns a copy of this table only when
# no config file exists yet; the GUI's reset-to-recommended reads the same
# table, so "what a fresh install does" has one definition.
CONFIG_DEFAULTS = {
    "extra_model_roots": [],
    "last_output_dir": "",
    "last_backend": "",
    "last_language": "he",
    "last_task": "transcribe",
    "last_device": "auto",
    "last_compute_type": "auto",
    "last_beam_size": 5,
    "last_vad_filter": True,
    # Matches SPEED_PRESETS["quality"], the default preset applied on
    # every launch — the other three advanced values agree with it too.
    "last_condition_on_previous_text": True,
    "last_batch_size": 0,
    "last_speed_preset": "quality",
    "last_formats": ["txt", "srt"],
    "experimental_recording": False,
    "overwrite_outputs": False,
    "last_diarize": False,
    "last_num_speakers": 0,
    "diarize_device": "auto",
}


def _migrate_old_filename() -> None:
    """Copy the config forward from the application's previous name."""
    if not CONFIG_PATH.exists() and _OLD_CONFIG_PATH.exists():
        try:
            shutil.copy2(_OLD_CONFIG_PATH, CONFIG_PATH)
            logger.info("Migrated config from %s to %s",
                        _OLD_CONFIG_PATH, CONFIG_PATH)
        except OSError:
            pass  # Fall through to defaults


def migrate_model_policy(config_data: dict) -> bool:
    """Discard cached per-language model picks when the model policy moves.

    ``last_model_<lang>`` holds the display label of the model the app itself
    chose last time, and that label outranks the current recommendation on the
    next launch. A label is not a stable identifier, so when
    ``MODEL_POLICY_VERSION`` advances the cached labels are dropped and each
    language is resolved again from the models module.

    Every governed language is cleared, not just the one whose model changed: a
    language whose model stayed put resolves straight back to the same one. A
    label is cleared only when it names a model this policy governs, so a pick
    made under another backend — whose models the policy says nothing about, and
    for which no recommendation would replace it — is left as the user left it.
    Returns True if anything changed, so the caller can persist the result.
    """
    if config_data.get("model_policy_version", 0) >= MODEL_POLICY_VERSION:
        return False
    governed = {info["friendly"] for info in KNOWN_MODELS.values()}
    stale = [key for key, label in config_data.items()
             if key.startswith("last_model_")
             and any(name in str(label) for name in governed)]
    for key in stale:
        del config_data[key]
    config_data["model_policy_version"] = MODEL_POLICY_VERSION
    if stale:
        logger.info("Model policy advanced to %d; re-resolving models for: %s",
                    MODEL_POLICY_VERSION,
                    ", ".join(k[len("last_model_"):] for k in stale))
    return True


def load_config() -> dict:
    """Load the user configuration, migrated and ready to use.

    A fresh install gets a copy of :data:`CONFIG_DEFAULTS` (a copy, so the
    caller's mutations never alias the table — its lists would be shared).
    An existing file is returned as it is on disk, unknown keys included;
    per-key fallbacks are the reader's job.
    """
    _migrate_old_filename()
    config_data = load_json(CONFIG_PATH, {
        k: (list(v) if isinstance(v, list) else v)
        for k, v in CONFIG_DEFAULTS.items()
    })
    # Persist immediately: the re-resolved model must survive a launch that
    # never reaches a save.
    if migrate_model_policy(config_data):
        save_config(config_data)
    return config_data


def save_config(config_data: dict) -> None:
    """Persist the configuration atomically."""
    save_json(CONFIG_PATH, config_data)
