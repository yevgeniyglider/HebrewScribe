"""The engines the application can transcribe with, and what each can do.

One record per engine, and one tuple holding them. Everything that has to
know which engine a run uses — the worker, the self-test, the terminal
command, the window — resolves the engine's name through
:func:`engine_named` and reads the answer off the record: how to load and
transcribe, which models to offer, which run options it honours, whether
its model cache can be purged and refetched. No other module compares an
engine's name to a literal; a test enforces it.

The list is fixed here. The application registers only its built-in
engines, and a name from the config file is looked up in this tuple by
equality: it never becomes a module path, a file to load, or anything else
that decides what gets imported. What an engine imports is named on its own
record, in this file.

``ENGINES`` is read through the module attribute at call time, everywhere.
Nothing binds it at import, holds it in a local, a class attribute or a
default argument, or derives a constant from it — the installed subset and
the names are functions. A test can then register a pretend engine with one
``patch.object`` and every consumer sees it. A test enforces this too.

Importing this module costs no engine. The loaders and transcribers live in
:mod:`hebrewscribe.core.worker` beside the helpers they share, and each hook
below reaches them when it is called.
"""

from dataclasses import dataclass
from typing import Callable, FrozenSet, List, Optional, Tuple

from hebrewscribe.core import models
from hebrewscribe.core.utils import is_package_installed


@dataclass(frozen=True)
class Engine:
    """One transcription engine, described without importing it.

    ``name`` is the string the config, the JSON output and the window use.
    ``package`` is the module the engine ships as: located to list it,
    imported by the self-test. ``hub_models`` is the curated list offered
    for download, in the order it is offered. ``detect_local_models`` finds
    copies already on this computer as ``(name, spec, path)`` — the identity
    the display names it by, the spec the engine loads, and where its files
    sit for measuring a size the table does not know (``None`` when the
    engine keeps a model as one file it names by spec). ``default_model``
    is what a terminal batch loads for a language when nothing is named.
    ``selftest_model`` is the small model the computer check loads.

    ``reads`` names the run options that change how the engine transcribes.
    An option not named here is accepted and ignored, and the window offers
    it only under an engine that reads it. ``may_use_mps`` says whether
    ``device="auto"`` can resolve to Apple's GPU. ``keeps_hub_cache`` says
    the engine's models sit in a cache the recovery path may purge and
    refetch. ``needs_ffmpeg_on_path`` says the engine decodes audio by
    shelling out to ffmpeg, so a run without it is warned about first.

    ``load(host, opts)`` returns ``(model, resolved_device)``.
    ``transcribe(host, model, file_path, opts, device, *, display_path,
    preview, word_timestamps)`` returns a ``TranscriptionResult``.
    """

    name: str
    package: str
    hub_models: Tuple[str, ...]
    detect_local_models: Callable[[List[str]],
                                  List[Tuple[str, str, Optional[str]]]]
    default_model: Callable[[str], str]
    selftest_model: str
    reads: FrozenSet[str]
    may_use_mps: bool
    keeps_hub_cache: bool
    needs_ffmpeg_on_path: bool
    load: Callable
    transcribe: Callable


# --- faster-whisper ---------------------------------------------------------

def _faster_whisper_load(host, opts):
    from hebrewscribe.core import worker
    return worker.load_faster_whisper(host, opts)


def _faster_whisper_transcribe(host, model, file_path, opts, device, *,
                               display_path=None, preview=None,
                               word_timestamps=None):
    from hebrewscribe.core import worker
    return worker.transcribe_faster(host, model, file_path, opts,
                                    display_path=display_path,
                                    preview=preview,
                                    word_timestamps=word_timestamps)


def _faster_whisper_local_models(extra_roots):
    return [(name, path, path) for name, path in
            models.detect_faster_whisper_local_models(extra_roots)]


def _faster_whisper_default_model(language):
    return (models.RECOMMENDED_MODEL.get(language)
            or models.FASTER_WHISPER_MODELS[0])


FASTER_WHISPER = Engine(
    name="faster-whisper",
    package="faster_whisper",
    hub_models=tuple(models.FASTER_WHISPER_MODELS),
    detect_local_models=_faster_whisper_local_models,
    default_model=_faster_whisper_default_model,
    selftest_model="Systran/faster-whisper-tiny",
    reads=frozenset({"device", "compute_type", "beam_size", "vad_filter",
                     "condition_on_previous_text", "batch_size"}),
    # CTranslate2 has no MPS path; on Apple Silicon it runs on the CPU.
    may_use_mps=False,
    keeps_hub_cache=True,
    # Audio reaches this engine as samples the app decoded with its bundled
    # ffmpeg; with none on PATH the engine decodes the file itself, so a run
    # without ffmpeg is not warned about.
    needs_ffmpeg_on_path=False,
    load=_faster_whisper_load,
    transcribe=_faster_whisper_transcribe,
)


# --- openai-whisper ---------------------------------------------------------

def _openai_whisper_load(host, opts):
    from hebrewscribe.core import worker
    return worker.load_openai_whisper(host, opts)


def _openai_whisper_transcribe(host, model, file_path, opts, device, *,
                               display_path=None, preview=None,
                               word_timestamps=None):
    # This engine never produces word timestamps, so the request is moot.
    from hebrewscribe.core import worker
    return worker.transcribe_openai(host, model, file_path, opts, device,
                                    display_path=display_path,
                                    preview=preview)


def _openai_whisper_local_models(extra_roots):
    return [(name, name, None)
            for name in models.detect_openai_cached_models()]


def _openai_whisper_default_model(language):
    return models.OPENAI_DEFAULT_MODEL


OPENAI_WHISPER = Engine(
    name="openai-whisper",
    package="whisper",
    hub_models=tuple(models.OPENAI_MODELS),
    detect_local_models=_openai_whisper_local_models,
    default_model=_openai_whisper_default_model,
    selftest_model="tiny",
    reads=frozenset({"device", "beam_size", "condition_on_previous_text"}),
    may_use_mps=True,
    # Its models are single files it fetches itself, outside the hub cache.
    keeps_hub_cache=False,
    needs_ffmpeg_on_path=True,
    load=_openai_whisper_load,
    transcribe=_openai_whisper_transcribe,
)


# --- the registry -----------------------------------------------------------

# In the order the application prefers them: the recommended engine first.
# The terminal command takes the first installed one, and the window lists
# and selects them in this order when nothing is saved.
ENGINES: Tuple[Engine, ...] = (FASTER_WHISPER, OPENAI_WHISPER)


def engine_names() -> List[str]:
    """Every engine's name, in registry order."""
    return [engine.name for engine in ENGINES]


def engine_named(name: str) -> "Engine":
    """The engine called *name*.

    The one place an engine is found by name, and the one place an unknown
    name is refused: a ``ValueError`` naming what was asked for and what is
    on offer.
    """
    for engine in ENGINES:
        if engine.name == name:
            return engine
    raise ValueError(f"Unknown backend '{name}'. "
                     f"Expected one of: {', '.join(sorted(engine_names()))}")


def installed_engines() -> List["Engine"]:
    """The engines whose package is on the path, in registry order.

    Located, not imported: importing an engine loads the native libraries
    it transcribes with and costs seconds, so the package is only found
    here. It is imported where it is used — by the worker at Start, and by
    the computer check, which is what reports an engine that is present but
    cannot load.
    """
    return [engine for engine in ENGINES
            if is_package_installed(engine.package)]
