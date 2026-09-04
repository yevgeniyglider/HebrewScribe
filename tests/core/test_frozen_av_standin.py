"""Frozen desktop builds carry no PyAV; a runtime hook stands in for it.

The stand-in has one contract: faster-whisper's audio module imports with
it in place, and any attempt to decode through it fails with an error that
names the bundled ffmpeg. Both halves are checked in a subprocess, so the
real ``av`` installed in a development environment is never displaced here.
"""
import subprocess
import sys
import unittest
from pathlib import Path

HOOK = Path(__file__).resolve().parents[2] / "scripts" / "rthook_no_pyav.py"

PROBE = """
import runpy, sys
runpy.run_path(sys.argv[1])
import av
assert issubclass(av.error.InvalidDataError, Exception)
for call in (av.open, av.audio.resampler.AudioResampler, av.audio.fifo.AudioFifo):
    try:
        call("x")
    except RuntimeError as exc:
        assert "ffmpeg" in str(exc), exc
    else:
        raise SystemExit("no error from %r" % (call,))
try:
    import faster_whisper.audio as audio
except ImportError:
    print("faster_whisper absent")
    raise SystemExit(0)
try:
    audio.decode_audio("nothing.wav")
except RuntimeError as exc:
    assert "ffmpeg" in str(exc), exc
else:
    raise SystemExit("decode_audio ran without PyAV")
print("ok")
"""


class TestTheStandIn(unittest.TestCase):
    def test_it_satisfies_faster_whisper_and_refuses_to_decode(self):
        result = subprocess.run(
            [sys.executable, "-c", PROBE, str(HOOK)],
            capture_output=True, text=True, timeout=180)
        self.assertEqual(result.returncode, 0, result.stderr)
