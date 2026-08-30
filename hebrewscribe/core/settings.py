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

from hebrewscribe.core import models
from hebrewscribe.core.models import KNOWN_MODELS, MODEL_POLICY_VERSION
from hebrewscribe.core.utils import load_json, save_json

logger = logging.getLogger("HebrewScribe")

CONFIG_PATH = Path.home() / ".hebrewscribe_config.json"
_OLD_CONFIG_PATH = Path.home() / ".whisper_hebrew_transcriber_config.json"

# The engine tuning each speed preset applies. Every front end reads this
# table rather than keeping a copy; the wording each preset is offered
# under is the front end's own.
SPEED_PRESETS = {
    "fast":     {"beam_size": 1, "vad_filter": True,
                 "condition_on_previous_text": False, "batch_size": 0},
    "balanced": {"beam_size": 3, "vad_filter": True,
                 "condition_on_previous_text": False, "batch_size": 0},
    "quality":  {"beam_size": 5, "vad_filter": True,
                 "condition_on_previous_text": True, "batch_size": 0},
}

# The preset a run uses when nobody has chosen one — a fresh install, and
# a terminal batch. CONFIG_DEFAULTS derives its fine-tune values from it.
DEFAULT_PRESET = "quality"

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
    "last_beam_size": SPEED_PRESETS[DEFAULT_PRESET]["beam_size"],
    "last_vad_filter": SPEED_PRESETS[DEFAULT_PRESET]["vad_filter"],
    "last_condition_on_previous_text":
        SPEED_PRESETS[DEFAULT_PRESET]["condition_on_previous_text"],
    "last_batch_size": SPEED_PRESETS[DEFAULT_PRESET]["batch_size"],
    "last_speed_preset": DEFAULT_PRESET,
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
    """Bring the per-language model picks up to the current policy.

    ``last_model_<lang>`` outranks the current recommendation on the next
    launch, so a policy change has to reach into what is cached there. The
    stages run in order and each config passes through only the ones it has
    not seen; returns True if anything changed, so the caller can persist.

    Version 1 discarded the cached display labels a model-recommendation
    change had made stale. Every governed language was cleared, not just the
    one whose model changed: a language whose model stayed put resolves
    straight back to the same one. A label is cleared only when it names a
    model this policy governs, so a pick made under another backend — whose
    models the policy says nothing about, and for which no recommendation
    would replace it — is left as the user left it.

    Version 2 converts the remaining display labels to model specs —
    repository ids and paths, the identifiers the engine actually loads —
    by reverse lookup over the known and locally detected models. A value
    that still reads as a stored label after conversion — a model detection
    could not see this launch, say one on a drive that is not connected —
    holds the version back so the conversion is tried again next launch;
    any other unconverted value is final, and the selection ladder falls
    through to the recommendation for one it cannot interpret.
    """
    version = config_data.get("model_policy_version", 0)
    if version >= MODEL_POLICY_VERSION:
        return False
    before = dict(config_data)
    if version < 1:
        governed = {info["friendly"] for info in KNOWN_MODELS.values()}
        stale = [key for key, label in config_data.items()
                 if key.startswith("last_model_")
                 and any(name in str(label) for name in governed)]
        for key in stale:
            del config_data[key]
        if stale:
            logger.info("Model policy: re-resolving models for: %s",
                        ", ".join(k[len("last_model_"):] for k in stale))
    remaining = _labels_to_specs(config_data) if version < 2 else 0
    config_data["model_policy_version"] = \
        1 if remaining else MODEL_POLICY_VERSION
    return config_data != before


# The label grammar of versions before 2.4.0, frozen. The version-2
# migration recognises the strings those versions wrote to the config by
# rebuilding them, so this must go on producing exactly what was written
# then, whatever the display later shows. The starred names and language
# words are literals for that reason — the tables they once came from
# move with the product. A test pins the output against stored strings.
_LEGACY_STARRED = frozenset({
    "ivrit-ai turbo v3", "distil-large-v3", "whisper large-v3",
})
_LEGACY_LANG_WORDS = {"he": "Hebrew", "en": "English"}


def _legacy_label(raw_name: str, source_tag: str,
                  path: str = "") -> str:
    """Compose the label an earlier version stored for *raw_name*.

    Given a *path*, a model whose size the table does not know is
    measured on disk, as the model list once did for a detected model.
    """
    info = KNOWN_MODELS.get(raw_name)
    if info:
        name = info["friendly"]
        lang = info.get("lang")
        prefix = "★ " if name in _LEGACY_STARRED else ""
    else:
        # The old grammar starred only known models: a folder whose own
        # name matches a starred display name was stored unstarred.
        name = raw_name
        lang = models._infer_lang(raw_name)
        prefix = ""
    size = models.MODEL_SIZES.get(name, "")
    suffix = f" · {size}" if size else ""
    word = _LEGACY_LANG_WORDS.get(lang, "Multilingual") if lang else "Multilingual"
    label = f"{prefix}{name} [{source_tag}] — {word}{suffix}"
    if path and "·" not in label:
        measured = models.dir_size_gb(Path(path))
        if measured:
            label = f"{label} · {measured}"
    return label


def _stored_label_keys(config_data: dict) -> list:
    """The pick keys whose values still read as stored display labels.

    Every label the old grammar composed carries a source tag and the
    em-dash separator; a spec — a repository id, a path, an openai model
    name — carries neither.
    """
    return [key for key, value in config_data.items()
            if key.startswith("last_model_") and isinstance(value, str)
            and " [" in value and "] — " in value]


def _labels_to_specs(config_data: dict) -> int:
    """Convert cached display labels to the specs they were composed from.

    Returns how many stored labels remain unconverted — labels naming
    models detection could not see this launch.
    """
    if not _stored_label_keys(config_data):
        return 0
    label_to_spec = {}
    for spec in list(models.FASTER_WHISPER_MODELS) + list(models.OPENAI_MODELS):
        for tag in ("hub", "local"):
            label_to_spec[_legacy_label(spec, tag)] = spec
    try:
        detected = models.detect_faster_whisper_local_models(
            config_data.get("extra_model_roots", []))
    except Exception:
        logger.debug("Local model detection failed during migration",
                     exc_info=True)
        detected = []
    pairs = [(_legacy_label(name, "local", path), path)
             for name, path in detected]
    pairs.sort(key=lambda x: x[0].lower())
    for label, actual in pairs:
        # A curated repository id wins over a detected copy of the same
        # model: the id stays loadable wherever the cache moves.
        label_to_spec.setdefault(label, actual)
    converted = []
    for key, value in list(config_data.items()):
        if not key.startswith("last_model_") or not isinstance(value, str):
            continue
        spec = label_to_spec.get(value)
        if spec and spec != value:
            config_data[key] = spec
            converted.append(key)
    if converted:
        logger.info("Model policy: cached picks now stored as specs for: %s",
                    ", ".join(k[len("last_model_"):] for k in converted))
    return len(_stored_label_keys(config_data))


_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def _as_type_of(value: object, default: object) -> object:
    """*value* read as the type *default* is, or *default* if it cannot be.

    Settings reach tk variables, and Tk parses what it is given rather than
    accepting anything: a value it cannot interpret raises where there is no
    window yet to report it. Reading every value against the type its default
    declares keeps that failure out of the launch, and costs the user at most
    the one setting that could not be read.
    """
    # bool before int: in Python a bool *is* an int, and "1" is a boolean the
    # user can plausibly have in the file.
    if isinstance(default, bool):
        if isinstance(value, bool):
            return value
        if isinstance(value, int):
            return bool(value)
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in _TRUE:
                return True
            if lowered in _FALSE:
                return False
        return default
    if isinstance(default, int):
        try:
            return int(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return default
    if isinstance(default, str):
        return value if isinstance(value, str) else default
    if isinstance(default, list):
        return list(value) if isinstance(value, list) else list(default)
    return value


def _readable_config(config_data: dict) -> dict:
    """Bring every key the defaults table names back to that key's type.

    Only those keys: a per-language model pick, or anything a later version
    of the app writes, is not this table's business and passes through as it
    was found.
    """
    for key, default in CONFIG_DEFAULTS.items():
        if key not in config_data:
            continue
        original = config_data[key]
        readable = _as_type_of(original, default)
        if readable != original or type(readable) is not type(original):
            logger.warning("Setting %r could not be read as stored (%r); "
                           "using %r", key, original, readable)
        config_data[key] = readable
    return config_data


def load_config() -> dict:
    """Load the user configuration, migrated and ready to use.

    A fresh install gets a copy of :data:`CONFIG_DEFAULTS` (a copy, so the
    caller's mutations never alias the table — its lists would be shared).
    An existing file keeps its unknown keys; the keys the table names are
    read back as the type it declares, so a file the app cannot interpret
    costs a setting rather than the launch.
    """
    _migrate_old_filename()
    config_data = _readable_config(load_json(CONFIG_PATH, {
        k: (list(v) if isinstance(v, list) else v)
        for k, v in CONFIG_DEFAULTS.items()
    }))
    # Persist immediately: the re-resolved model must survive a launch that
    # never reaches a save.
    if migrate_model_policy(config_data):
        save_config(config_data)
    return config_data


def save_config(config_data: dict) -> None:
    """Persist the configuration atomically."""
    save_json(CONFIG_PATH, config_data)
