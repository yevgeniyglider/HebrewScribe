"""Tests for hebrewscribe.core.diarize — pure assignment logic and IO layer.

The assignment core is tested with faked turns/annotations (deterministic;
no pyannote needed). IO tests patch urllib/subprocess; torch-dependent
waveform tests skip cleanly when torch is not installed.
"""

import hashlib
import importlib.util
import io
import os
import tarfile
import time
from pathlib import Path

import pytest

from hebrewscribe.core import diarize
from hebrewscribe.core.diarize import (
    DiarizationCancelled,
    DiarizationUnavailable,
    annotation_to_turns,
    assign_speakers_to_segments,
    build_speaker_map,
    download_weights,
    is_diarization_available,
    resolve_weights_dir,
    weights_complete,
)

from tests.helpers import MockApp, write_wav as _write_wav

_HAS_TORCH = importlib.util.find_spec("torch") is not None


def _w(word, start, end):
    return {"start": start, "end": end, "word": word}


def _seg(start, end, text, words=None):
    seg = {"id": 0, "start": start, "end": end, "text": text}
    if words is not None:
        seg["words"] = words
    return seg


TWO_TURNS = [
    {"start": 0.0, "end": 3.0, "speaker": "SPEAKER_00"},
    {"start": 3.0, "end": 6.0, "speaker": "SPEAKER_01"},
]


# ---------------------------------------------------------------------------
# Word-level assignment
# ---------------------------------------------------------------------------

class TestWordLevelAssignment:
    def test_two_speaker_segment_splits(self):
        words = [_w("Hello", 0.2, 0.8), _w(" there", 1.0, 1.6),
                 _w(" friend", 2.0, 2.6), _w(" thanks", 3.4, 4.0),
                 _w(" bye", 4.5, 5.1)]
        out = assign_speakers_to_segments(
            [_seg(0.0, 6.0, "Hello there friend thanks bye", words)], TWO_TURNS)
        assert len(out) == 2
        first, second = out
        assert first["speaker"] == "SPEAKER_00"
        assert second["speaker"] == "SPEAKER_01"
        assert first["text"] == "Hello there friend"
        assert second["text"] == "thanks bye"
        # First sub keeps segment start; last keeps segment end; the
        # boundary is the next run's first word start.
        assert first["start"] == 0.0
        assert first["end"] == 3.4
        assert second["start"] == 3.4
        assert second["end"] == 6.0

    def test_word_midpoint_rule(self):
        # Word 2.8-3.4: midpoint 3.1 lands in the second turn.
        words = [_w("x", 2.8, 3.4)]
        out = assign_speakers_to_segments([_seg(2.8, 3.4, "x", words)], TWO_TURNS)
        assert out[0]["speaker"] == "SPEAKER_01"

    def test_short_single_word_flip_absorbed(self):
        turns = [
            {"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00"},
            {"start": 2.0, "end": 2.9, "speaker": "SPEAKER_01"},
            {"start": 2.9, "end": 6.0, "speaker": "SPEAKER_00"},
        ]
        words = [_w("a", 0.2, 0.8), _w(" b", 1.0, 1.6),
                 _w(" c", 2.1, 2.4),  # 0.3 s, midpoint 2.25 -> SPEAKER_01
                 _w(" d", 3.0, 3.6), _w(" e", 4.0, 4.6)]
        out = assign_speakers_to_segments([_seg(0.0, 6.0, "a b c d e", words)],
                                          turns)
        assert len(out) == 1
        assert out[0]["speaker"] == "SPEAKER_00"
        # No split: original whisper text kept verbatim.
        assert out[0]["text"] == "a b c d e"

    def test_long_single_word_flip_splits(self):
        turns = [
            {"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00"},
            {"start": 2.0, "end": 2.9, "speaker": "SPEAKER_01"},
            {"start": 2.9, "end": 6.0, "speaker": "SPEAKER_00"},
        ]
        words = [_w("a", 0.2, 0.8), _w(" b", 1.0, 1.6),
                 _w(" c", 2.0, 2.9),  # 0.9 s >= threshold -> real flip
                 _w(" d", 3.0, 3.6), _w(" e", 4.0, 4.6)]
        out = assign_speakers_to_segments([_seg(0.0, 6.0, "a b c d e", words)],
                                          turns)
        assert [s["speaker"] for s in out] == [
            "SPEAKER_00", "SPEAKER_01", "SPEAKER_00"]
        assert out[1]["text"] == "c"

    def test_flip_at_segment_edge_absorbs_forward(self):
        turns = [
            {"start": 0.0, "end": 0.5, "speaker": "SPEAKER_01"},
            {"start": 0.5, "end": 6.0, "speaker": "SPEAKER_00"},
        ]
        words = [_w("a", 0.1, 0.3),  # 0.2 s, no previous run -> absorbs forward
                 _w(" b", 0.6, 1.2), _w(" c", 1.5, 2.0)]
        out = assign_speakers_to_segments([_seg(0.0, 6.0, "a b c", words)],
                                          turns)
        assert len(out) == 1
        assert out[0]["speaker"] == "SPEAKER_00"

    def test_gap_midpoint_nearest_turn(self):
        turns = [
            {"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00"},
            {"start": 4.0, "end": 6.0, "speaker": "SPEAKER_01"},
        ]
        words = [_w("a", 2.3, 2.7)]  # midpoint 2.5: 0.5 past S00, 1.5 to S01
        out = assign_speakers_to_segments([_seg(2.3, 2.7, "a", words)], turns)
        assert out[0]["speaker"] == "SPEAKER_00"
        words = [_w("b", 3.7, 4.1)]  # midpoint 3.9: nearer to S01
        out = assign_speakers_to_segments([_seg(3.7, 4.1, "b", words)], turns)
        assert out[0]["speaker"] == "SPEAKER_01"

    def test_output_monotonic_nonoverlapping_renumbered(self):
        words = [_w("a", 0.2, 0.8), _w(" b", 3.4, 4.0), _w(" c", 4.5, 5.1)]
        out = assign_speakers_to_segments([_seg(0.0, 6.0, "a b c", words)],
                                          TWO_TURNS)
        assert [s["id"] for s in out] == list(range(len(out)))
        for i, seg in enumerate(out):
            assert seg["start"] <= seg["end"]
            if i:
                assert out[i - 1]["end"] == seg["start"]


# ---------------------------------------------------------------------------
# Segment-level fallback
# ---------------------------------------------------------------------------

class TestSegmentFallback:
    def test_no_words_max_overlap(self):
        out = assign_speakers_to_segments([_seg(0.0, 2.0, "hi")], TWO_TURNS)
        assert out[0]["speaker"] == "SPEAKER_00"
        out = assign_speakers_to_segments([_seg(3.5, 5.5, "bye")], TWO_TURNS)
        assert out[0]["speaker"] == "SPEAKER_01"

    def test_overlap_tie_earliest_seen(self):
        out = assign_speakers_to_segments([_seg(1.0, 5.0, "even")], TWO_TURNS)
        # 2.0 s overlap with each turn: tie goes to the earliest-seen speaker.
        assert out[0]["speaker"] == "SPEAKER_00"

    def test_broken_word_times_fall_back(self):
        words = [_w("a", 0.2, 0.8), _w(" b", 500.0, 500.4)]  # way outside seg
        out = assign_speakers_to_segments([_seg(0.0, 6.0, "a b", words)],
                                          TWO_TURNS)
        assert len(out) == 1  # no split — fallback path
        assert out[0]["speaker"] == "SPEAKER_00"
        assert out[0]["text"] == "a b"

    def test_nan_word_times_fall_back_not_crash(self):
        # NaN passes isinstance checks and poisons ordered comparisons; the
        # usability gate must reject it so the segment demotes cleanly to
        # segment-level assignment instead of crashing the whole file.
        nan = float("nan")
        words = [_w("a", 0.2, 0.8), _w(" b", nan, nan)]
        out = assign_speakers_to_segments([_seg(0.0, 6.0, "a b", words)],
                                          TWO_TURNS)
        assert len(out) == 1
        assert out[0]["speaker"] == "SPEAKER_00"
        assert out[0]["text"] == "a b"
        # NaN end only
        words = [_w("a", 0.2, 0.8), _w(" b", 1.0, nan)]
        out = assign_speakers_to_segments([_seg(0.0, 6.0, "a b", words)],
                                          TWO_TURNS)
        assert len(out) == 1
        assert out[0]["speaker"] == "SPEAKER_00"

    def test_no_turns_speaker_none_and_empty_map(self):
        out = assign_speakers_to_segments([_seg(0.0, 2.0, "hi")], [])
        assert out[0]["speaker"] is None
        assert build_speaker_map(out, "he") == {}

    def test_zero_overlap_nearest_turn(self):
        turns = [{"start": 10.0, "end": 12.0, "speaker": "SPEAKER_00"}]
        out = assign_speakers_to_segments([_seg(0.0, 2.0, "early")], turns)
        assert out[0]["speaker"] == "SPEAKER_00"

    def test_inputs_not_mutated(self):
        words = [_w("a", 0.2, 0.8), _w(" b", 3.4, 4.0)]
        seg = _seg(0.0, 6.0, "a b", words)
        segments = [seg]
        assign_speakers_to_segments(segments, TWO_TURNS)
        assert seg["text"] == "a b"
        assert "speaker" not in seg
        assert len(seg["words"]) == 2


# ---------------------------------------------------------------------------
# Labels & annotation flattening
# ---------------------------------------------------------------------------

class TestSpeakerMap:
    def test_first_appearance_order_and_hebrew(self):
        segs = [
            {"speaker": "SPEAKER_01"},
            {"speaker": "SPEAKER_00"},
            {"speaker": "SPEAKER_01"},
            {"speaker": None},
        ]
        mapping = build_speaker_map(segs, "he")
        assert list(mapping.items()) == [
            ("SPEAKER_01", "דובר 1"), ("SPEAKER_00", "דובר 2")]

    def test_default_label_for_other_languages(self):
        segs = [{"speaker": "SPEAKER_00"}]
        assert build_speaker_map(segs, "en")["SPEAKER_00"] == "Speaker 1"
        assert build_speaker_map(segs, None)["SPEAKER_00"] == "Speaker 1"


class _FakeTurn:
    def __init__(self, start, end):
        self.start = start
        self.end = end


class _FakeAnnotation:
    def __init__(self, rows):
        self._rows = rows

    def itertracks(self, yield_label=False):
        assert yield_label
        for start, end, label in self._rows:
            yield _FakeTurn(start, end), "_", label


class TestAnnotationToTurns:
    def test_flatten_and_sort(self):
        ann = _FakeAnnotation([
            (3.0, 6.0, "SPEAKER_01"), (0.0, 3.0, "SPEAKER_00")])
        turns = annotation_to_turns(ann)
        assert turns == TWO_TURNS


# ---------------------------------------------------------------------------
# Weights resolution & download
# ---------------------------------------------------------------------------

def _make_weights_dir(root):
    d = root / "diarization" / diarize.COMMUNITY1_DIR_NAME
    for rel in diarize.EXPECTED_FILES:
        f = d / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"stub-weights")
    return d


class TestWeightsResolution:
    def test_resolve_source_install(self, tmp_path, monkeypatch):
        monkeypatch.setattr(diarize, "get_models_dir", lambda: tmp_path)
        d = _make_weights_dir(tmp_path)
        assert resolve_weights_dir() == d

    def test_resolve_incomplete_returns_none(self, tmp_path, monkeypatch):
        monkeypatch.setattr(diarize, "get_models_dir", lambda: tmp_path)
        d = _make_weights_dir(tmp_path)
        (d / diarize.EXPECTED_FILES[1]).write_bytes(b"")  # empty file
        assert resolve_weights_dir() is None
        assert not weights_complete(d)


def _weights_tarball(pad_bytes=0):
    """An in-memory tar.gz with the community-1 layout."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel in diarize.EXPECTED_FILES:
            payload = b"stub-weights" + b"\x00" * pad_bytes
            info = tarfile.TarInfo(
                name=f"{diarize.COMMUNITY1_DIR_NAME}/{rel}")
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
    return buf.getvalue()


class _FakeResponse:
    def __init__(self, data, on_read=None):
        self._buf = io.BytesIO(data)
        self.headers = {"Content-Length": str(len(data))}
        self._on_read = on_read

    def read(self, n=-1):
        chunk = self._buf.read(n)
        if self._on_read:
            self._on_read()
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class TestDownloadWeights:
    def _patch_urlopen(self, monkeypatch, data, on_read=None):
        monkeypatch.setattr(
            diarize.urllib.request, "urlopen",
            lambda *a, **k: _FakeResponse(data, on_read=on_read))

    def test_download_events_and_result(self, tmp_path, monkeypatch):
        data = _weights_tarball()
        self._patch_urlopen(monkeypatch, data)
        # Match the pin to this test's tarball so verification passes.
        monkeypatch.setattr(diarize, "DIARIZATION_WEIGHTS_SHA256",
                            hashlib.sha256(data).hexdigest())
        host = MockApp()
        dest = tmp_path / "diarization" / diarize.COMMUNITY1_DIR_NAME
        result = download_weights(host, dest)
        assert result == dest
        assert weights_complete(dest)
        kinds = [k for k, _ in host.events]
        assert "download_start" in kinds
        assert "download_progress" in kinds
        assert "download_done" in kinds
        prog = [p for k, p in host.events if k == "download_progress"][-1]
        assert prog["downloaded"] == prog["total"] > 0

    def test_corrupt_archive_raises_and_no_dest(self, tmp_path, monkeypatch):
        data = b"this is not a tarball"
        self._patch_urlopen(monkeypatch, data)
        # Match the pin so the failure exercised is tar extraction, not checksum.
        monkeypatch.setattr(diarize, "DIARIZATION_WEIGHTS_SHA256",
                            hashlib.sha256(data).hexdigest())
        host = MockApp()
        dest = tmp_path / "diarization" / diarize.COMMUNITY1_DIR_NAME
        with pytest.raises(DiarizationUnavailable):
            download_weights(host, dest)
        assert not dest.exists()
        # temp dirs cleaned up (mkdtemp uses dir=dest.parent)
        assert list(dest.parent.glob(".tmp-diarization-*")) == []

    def test_checksum_mismatch_raises(self, tmp_path, monkeypatch):
        self._patch_urlopen(monkeypatch, _weights_tarball())
        monkeypatch.setattr(diarize, "DIARIZATION_WEIGHTS_SHA256", "0" * 64)
        host = MockApp()
        dest = tmp_path / "diarization" / diarize.COMMUNITY1_DIR_NAME
        with pytest.raises(DiarizationUnavailable):
            download_weights(host, dest)
        assert not dest.exists()

    def test_cancel_mid_stream(self, tmp_path, monkeypatch):
        host = MockApp()

        def cancel_after_read():
            host.cancel_requested = True

        # Pad so the payload spans multiple 64 KiB chunks.
        self._patch_urlopen(monkeypatch, _weights_tarball(pad_bytes=200_000),
                            on_read=cancel_after_read)
        dest = tmp_path / "diarization" / diarize.COMMUNITY1_DIR_NAME
        with pytest.raises(DiarizationCancelled):
            download_weights(host, dest)
        assert not dest.exists()
        # temp dirs cleaned up (mkdtemp uses dir=dest.parent)
        assert list(dest.parent.glob(".tmp-diarization-*")) == []

    def test_failed_download_still_posts_download_done(self, tmp_path,
                                                       monkeypatch):
        """The terminal event must fire on failure too, or the GUI's
        status-bar device line stays stuck on download progress."""
        self._patch_urlopen(monkeypatch, b"this is not a tarball")
        host = MockApp()
        dest = tmp_path / "diarization" / diarize.COMMUNITY1_DIR_NAME
        with pytest.raises(DiarizationUnavailable):
            download_weights(host, dest)
        kinds = [k for k, _ in host.events]
        assert "download_done" in kinds

    def test_symlink_member_rejected_in_fallback_extract(self, tmp_path):
        """The manual (pre-filter=) extraction path must reject link members."""
        evil = io.BytesIO()
        with tarfile.open(fileobj=evil, mode="w:gz") as tf:
            info = tarfile.TarInfo(name="community-1/config.yaml")
            info.type = tarfile.SYMTYPE
            info.linkname = "/etc/passwd"
            tf.addfile(info)
        tar_path = tmp_path / "evil.tar.gz"
        tar_path.write_bytes(evil.getvalue())
        dest = tmp_path / "extract"
        dest.mkdir()

        class _NoFilterTar:
            """Force the fallback branch regardless of Python version."""

            def __init__(self, real):
                self._real = real

            def extractall(self, path, filter=None):
                if filter is not None:
                    raise TypeError("filter not supported")
                self._real.extractall(path)

            def __getattr__(self, name):
                return getattr(self._real, name)

        import contextlib

        orig_open = tarfile.open

        @contextlib.contextmanager
        def fake_open(path, mode):
            with orig_open(path, mode) as real:
                yield _NoFilterTar(real)

        tarfile.open = fake_open
        try:
            with pytest.raises(DiarizationUnavailable, match="Link member"):
                diarize._safe_extract_tar(tar_path, dest)
        finally:
            tarfile.open = orig_open


class TestDiarizeHookPause:
    def test_hook_waits_while_paused(self):
        """The pipeline hook must honor Pause between hooked batches — the
        only pause point inside a potentially minutes-long diarize pass."""
        import threading

        class _FakePipeline:
            def __call__(self, waveform, num_speakers=None, hook=None):
                hook("segmentation", None, total=10, completed=5)
                return "ann"

        host = MockApp()
        host.pause_event.clear()  # paused
        threading.Timer(0.3, host.pause_event.set).start()
        out = diarize.diarize_waveform(_FakePipeline(), {"waveform": None},
                                       host, Path("/a/x.wav"))
        assert out == "ann"
        kinds = [k for k, _ in host.events]
        assert "paused" in kinds
        assert "resumed" in kinds

    def test_hook_cancel_while_paused_raises(self):
        from hebrewscribe.core.worker import CancelledByUser

        class _FakePipeline:
            def __call__(self, waveform, num_speakers=None, hook=None):
                hook("segmentation", None, total=10, completed=5)
                return "ann"

        host = MockApp()
        host.pause_event.clear()

        def _cancel():
            host.cancel_requested = True

        import threading
        threading.Timer(0.3, _cancel).start()
        with pytest.raises(CancelledByUser):
            diarize.diarize_waveform(_FakePipeline(), {"waveform": None},
                                     host, Path("/a/x.wav"))


class TestAvailability:
    def test_env_set_before_probe(self, monkeypatch):
        monkeypatch.delenv("PYANNOTE_METRICS_ENABLED", raising=False)
        seen = {}

        def fake_probe(name):
            seen["env"] = os.environ.get("PYANNOTE_METRICS_ENABLED")
            return False

        monkeypatch.setattr(diarize, "is_package_available", fake_probe)
        assert is_diarization_available() is False
        assert seen["env"] == "false"


# ---------------------------------------------------------------------------
# Waveform loading (needs torch)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _HAS_TORCH, reason="torch not installed")
class TestLoadWaveform:
    def test_16k_mono_pcm_fast_path(self, tmp_path):
        wav = tmp_path / "a.wav"
        _write_wav(wav)
        out = diarize.load_waveform(wav)
        assert out["sample_rate"] == 16000
        assert tuple(out["waveform"].shape)[0] == 1
        assert out["waveform"].shape[1] == 4000
        assert str(out["waveform"].dtype) == "torch.float32"
        assert float(out["waveform"].abs().max()) <= 1.0

    def test_16k_stereo_downmixed(self, tmp_path):
        wav = tmp_path / "st.wav"
        _write_wav(wav, channels=2)
        out = diarize.load_waveform(wav)
        assert tuple(out["waveform"].shape)[0] == 1
        assert out["waveform"].shape[1] == 4000

    def test_non_16k_uses_ffmpeg(self, tmp_path, monkeypatch):
        wav = tmp_path / "hi.wav"
        _write_wav(wav, rate=44100)
        calls = {}

        def fake_run(cmd, **kwargs):
            calls["cmd"] = cmd
            _write_wav(cmd[-1])  # ffmpeg "writes" a conforming file

            class R:
                returncode = 0
            return R()

        monkeypatch.setattr(diarize, "run_command", fake_run)
        out = diarize.load_waveform(wav)
        assert out["sample_rate"] == 16000
        assert "-ar" in calls["cmd"] and "16000" in calls["cmd"]

    def test_unreadable_raises_unavailable(self, tmp_path, monkeypatch):
        bad = tmp_path / "bad.wav"
        bad.write_bytes(b"not audio")

        def fail_run(cmd, **kwargs):
            class R:
                returncode = 1
                stderr = "bad.wav: Invalid data found when processing input"
            return R()

        monkeypatch.setattr(diarize, "run_command", fail_run)
        with pytest.raises(DiarizationUnavailable):
            diarize.load_waveform(bad)


class TestDiarizeTailPhaseLabel:
    """Clustering and reconstruction run without the hook.

    The bar stops at the ceiling of the last hooked phase, so the final
    embeddings tick names the stage that follows.
    """

    @staticmethod
    def _progress_for(calls):
        """The current_progress payloads that one hooked run posts."""
        class _FakePipeline:
            def __call__(self, waveform, num_speakers=None, hook=None):
                for step, completed, total in calls:
                    hook(step, None, total=total, completed=completed)
                return "ann"

        host = MockApp()
        diarize.diarize_waveform(_FakePipeline(), {"waveform": None},
                                 host, Path("/a/x.wav"))
        return [p for k, p in host.events if k == "current_progress"]

    @classmethod
    def _phases_for(cls, calls):
        return [p.get("phase") for p in cls._progress_for(calls)]

    def test_a_mid_embeddings_tick_keeps_the_identifying_label(self):
        # One tick per scenario: the 0.25 s throttle drops an unfinished tick
        # that follows another too closely, which is its job.
        phases = self._phases_for([("embeddings", 5, 10)])
        assert phases == ["identifying_speakers"]

    def test_the_final_embeddings_tick_names_the_tail(self):
        phases = self._phases_for([("embeddings", 5, 10),
                                   ("embeddings", 10, 10)])
        assert phases[-1] == "grouping_speakers"
        assert phases[0] == "identifying_speakers"

    def test_a_finished_segmentation_pass_is_not_the_tail(self):
        # Embeddings still follow segmentation, so the stage has not changed.
        phases = self._phases_for([("segmentation", 10, 10)])
        assert phases == ["identifying_speakers"]

    def test_the_bar_is_not_pushed_past_the_hooked_ceiling(self):
        last = diarize._LAST_HOOKED_STEP
        percents = [p.get("percent")
                    for p in self._progress_for([(last, 10, 10)])]
        assert percents == [diarize._HOOK_PHASE_RANGES[last][1]]

    def test_the_spans_match_the_steps_shares_of_the_work(self):
        """The bar's geometry follows the work's geometry: segmentation is
        a small slice of the pass's wall time and embeddings nearly all of
        it, so their spans say so. A span table that gave the short step
        most of the bar made every honest pass read as a stall."""
        seg = diarize._HOOK_PHASE_RANGES["segmentation"]
        emb = diarize._HOOK_PHASE_RANGES["embeddings"]
        assert seg == (0.0, 8.0)
        assert emb == (8.0, 97.0)
        # Contiguous, and the long step owns the bulk of the bar.
        assert seg[1] == emb[0]
        assert (emb[1] - emb[0]) > 10 * (seg[1] - seg[0])


class TestThePassEta:
    """The speaker pass's remaining time, measured from the hook's own
    tick rate — never promised before there is a rate to measure."""

    def test_silent_outside_the_last_hooked_step(self):
        eta = diarize._PassEta()
        assert eta.sample("segmentation", 5, 10, now=100.0, paused=0.0)             is None
        assert eta.sample("segmentation", 9, 10, now=130.0, paused=0.0)             is None

    def test_silent_until_it_has_watched_enough(self):
        eta = diarize._PassEta()
        last = diarize._LAST_HOOKED_STEP
        assert eta.sample(last, 0, 100, now=0.0, paused=0.0) is None
        assert eta.sample(last, 5, 100, now=5.0, paused=0.0) is None

    def test_projects_the_step_from_its_measured_rate(self):
        eta = diarize._PassEta()
        last = diarize._LAST_HOOKED_STEP
        eta.sample(last, 0, 100, now=0.0, paused=0.0)
        # 20 units in 20 s: one unit per second, 80 to go, plus the tail.
        got = eta.sample(last, 20, 100, now=20.0, paused=0.0)
        assert got == 80.0 + diarize._ETA_TAIL_SEC

    def test_follows_a_pace_change_instead_of_averaging_it_away(self):
        eta = diarize._PassEta()
        last = diarize._LAST_HOOKED_STEP
        # 60 s at 1 unit/s, then 60 s at 0.2 units/s. An estimate rated
        # from the step's first tick would keep promising the early pace.
        completed = 0.0
        for t in range(0, 61, 5):
            completed = float(t)
            eta.sample(last, completed, 200.0, now=float(t), paused=0.0)
        got = None
        for t in range(65, 121, 5):
            completed += 1.0
            got = eta.sample(last, completed, 200.0, now=float(t),
                             paused=0.0)
        # 128 units to go at the recent 0.2/s: ~640 s, nowhere near the
        # ~213 s the cumulative rate would claim.
        assert got is not None and got > 400.0

    def test_paused_time_is_not_working_time(self):
        eta = diarize._PassEta()
        last = diarize._LAST_HOOKED_STEP
        eta.sample(last, 0, 100, now=0.0, paused=0.0)
        # 30 s on the clock, 10 s of it paused: the rate is 1 unit/s.
        got = eta.sample(last, 20, 100, now=30.0, paused=10.0)
        assert got == 80.0 + diarize._ETA_TAIL_SEC

    def test_the_hook_posts_it(self, ):
        """One run whose embeddings step ticks past the window posts a
        real eta on the later tick."""

        class _SlowPipeline:
            def __call__(self, waveform, num_speakers=None, hook=None):
                real = time.monotonic
                base = real()
                # The window is time-based; step the clock instead of
                # sleeping through it.
                fake = {"t": base}
                time.monotonic = lambda: fake["t"]
                try:
                    hook("embeddings", None, total=100, completed=0)
                    fake["t"] = base + diarize._ETA_MIN_WINDOW_SEC + 5.0
                    hook("embeddings", None, total=100, completed=50)
                finally:
                    time.monotonic = real
                return "ann"

        host = MockApp()
        diarize.diarize_waveform(_SlowPipeline(), {"waveform": None},
                                 host, Path("/a/x.wav"))
        etas = [p.get("eta") for k, p in host.events
                if k == "current_progress"]
        assert etas and etas[-1] is not None and etas[-1] > 0


# ---------------------------------------------------------------------------
# Loading the waveform: ask the cheap question first, and answer Cancel
# ---------------------------------------------------------------------------

class TestLoadWaveformStopsEarly:
    """load_waveform gives up as early as the audio allows.

    A wrong rate is refused before the frames are decoded, and a run that is
    cancelled stops both before the ffmpeg conversion and during it."""

    def test_the_wrong_rate_is_refused_before_the_frames_are_read(self, tmp_path):
        from hebrewscribe.core import diarize as dz
        p = _write_wav(tmp_path / "a.wav", rate=44100, seconds=1)
        read = []
        real_open = dz.wave.open

        class _Spy:
            def __init__(self, wf):
                self._wf = wf

            def __enter__(self):
                return self

            def __exit__(self, *a):
                self._wf.close()

            def __getattr__(self, name):
                if name == "readframes":
                    read.append(True)
                return getattr(self._wf, name)

        dz.wave.open = lambda *a, **k: _Spy(real_open(*a, **k))
        try:
            with pytest.raises(ValueError):
                dz._read_wave_file(p)
        finally:
            dz.wave.open = real_open
        assert read == [], "the frames were decoded before the rate was checked"

    def test_the_right_rate_is_still_read(self, tmp_path):
        from hebrewscribe.core import diarize as dz
        p = _write_wav(tmp_path / "b.wav", rate=16000, seconds=1)
        arr, rate = dz._read_wave_file(p)
        assert rate == 16000
        assert len(arr) == 16000

    @pytest.mark.skipif(not _HAS_TORCH, reason="torch not installed")
    def test_a_cancel_is_answered_before_the_conversion(self, tmp_path,
                                                        monkeypatch):
        from hebrewscribe.core import diarize as dz
        from hebrewscribe.core.worker import CancelledByUser
        p = _write_wav(tmp_path / "c.wav", rate=44100, seconds=1)

        host = MockApp()
        host.cancel_requested = True
        ran = []
        monkeypatch.setattr(dz, "run_command",
                            lambda *a, **k: ran.append(True))
        with pytest.raises(CancelledByUser):
            dz.load_waveform(p, host)
        assert ran == [], "ffmpeg ran after the run was cancelled"

    @pytest.mark.skipif(not _HAS_TORCH, reason="torch not installed")
    def test_a_cancel_during_the_conversion_stops_it(self, tmp_path,
                                                     monkeypatch):
        # Cancel pressed a second into a multi-hour conversion must land
        # there, not once ffmpeg has finished with the file.
        from hebrewscribe.core import diarize as dz
        from hebrewscribe.core.worker import CancelledByUser
        p = _write_wav(tmp_path / "e.wav", rate=44100, seconds=1)

        host = MockApp()
        polls = []

        def fake_run(cmd, *, on_poll=None, **kwargs):
            polls.append(on_poll)
            host.cancel_requested = True  # the conversion is under way
            on_poll()
            raise AssertionError("the conversion was not stopped")

        monkeypatch.setattr(dz, "run_command", fake_run)
        with pytest.raises(CancelledByUser):
            dz.load_waveform(p, host)
        assert polls and polls[0] is not None, \
            "the conversion was given no way to hear Cancel"

    @pytest.mark.skipif(not _HAS_TORCH, reason="torch not installed")
    def test_without_a_host_it_still_converts(self, tmp_path, monkeypatch):
        # The pure-loading callers pass no host; the conversion still runs for
        # them, with nothing to ask about Cancel.
        from hebrewscribe.core import diarize as dz
        p = _write_wav(tmp_path / "d.wav", rate=44100, seconds=1)
        polls = []

        def fake_run(cmd, *, on_poll=None, **kwargs):
            polls.append(on_poll)
            _write_wav(cmd[-1])  # ffmpeg "writes" a conforming file

            class R:
                returncode = 0
            return R()

        monkeypatch.setattr(dz, "run_command", fake_run)
        out = dz.load_waveform(p)
        assert polls == [None]
        assert out["waveform"].shape[1] == 4000
