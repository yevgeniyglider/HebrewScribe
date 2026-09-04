"""Stand in for PyAV inside frozen desktop builds.

The application decodes every file with the ffmpeg it bundles and hands the
transcription engine samples, so PyAV, whose wheel carries a second build of
the FFmpeg libraries, is left out of the package. faster-whisper imports
``av`` at module level and reaches it only inside ``decode_audio``; nothing
else in the package imports it. This hook satisfies that import and turns
any call into a clear error, so a path that would need PyAV cannot decode
silently with something else.

Both PyInstaller specs register this hook and exclude the real package.
Nothing on disk is named ``av``.
"""
import sys
import types

_MESSAGE = ("HebrewScribe decodes audio with its bundled ffmpeg; "
            "PyAV is not part of this build.")


def _refuse(*args, **kwargs):
    raise RuntimeError(_MESSAGE)


class _Unavailable:
    def __init__(self, *args, **kwargs):
        _refuse()


class InvalidDataError(Exception):
    """Named by faster-whisper's decoder in an ``except`` clause."""


_av = types.ModuleType("av")
_audio = types.ModuleType("av.audio")
_resampler = types.ModuleType("av.audio.resampler")
_fifo = types.ModuleType("av.audio.fifo")
_error = types.ModuleType("av.error")

_resampler.AudioResampler = _Unavailable
_fifo.AudioFifo = _Unavailable
_error.InvalidDataError = InvalidDataError
_audio.resampler = _resampler
_audio.fifo = _fifo
_av.audio = _audio
_av.error = _error
_av.open = _refuse

for _module in (_av, _audio, _resampler, _fifo, _error):
    sys.modules[_module.__name__] = _module
