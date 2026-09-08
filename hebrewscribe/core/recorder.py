"""Live speech-to-text recorder: microphone capture, VAD, and transcription.

This module handles continuous recording with voice activity detection.
Audio is captured from the microphone, speech boundaries are detected
using Silero VAD, and each speech segment is transcribed using the
same faster-whisper backend as batch mode.

Communication with the GUI happens through an event callback.
"""

import collections
import logging
import queue
import sys
import threading
import time
from typing import Callable, Optional

import numpy as np

from hebrewscribe.core.utils import download_percent
from hebrewscribe.core.hw import cuda_available
from hebrewscribe.core.models import is_hub_repo_id

logger = logging.getLogger("HebrewScribe")

# Audio constants
SAMPLE_RATE = 16000
CHUNK_SAMPLES = 512  # 32ms at 16kHz — required by Silero VAD

# How long the microphone may deliver nothing before the panel stops claiming
# to be listening. Chunks arrive every 32 ms, so this is a long silence by the
# stream's own standards and never fires on an ordinary pause in speech.
MIC_STALL_SECONDS = 4.0
# How often the stall is repeated while it lasts. Long enough not to nag,
# short enough to reclaim the label from a status posted over it.
MIC_STALL_REPEAT_SECONDS = 10.0
# How long Stop waits for each worker thread. Long enough for a segment
# already being transcribed; a thread that outlasts it is announced only
# when a segment really is still on its way.
STOP_JOIN_SECONDS = 5.0
MAX_SPEECH_SECONDS = 30  # Force-transcribe if speech exceeds this
MIN_SPEECH_SECONDS = 0.3  # Ignore segments shorter than this


def privacy_settings_name() -> str:
    """Where this platform keeps microphone permission, in its own words.

    Named per platform because the sentence is read by someone about to go
    looking for the setting, and sending a Windows user to "System Settings"
    sends them somewhere that does not exist.
    """
    if sys.platform == "darwin":
        return "System Settings"
    if sys.platform == "win32":
        return "Windows Settings, under Privacy & security"
    return "your system settings"


class LiveRecorder:
    """Continuous speech-to-text recorder using VAD + faster-whisper.

    Parameters
    ----------
    event_callback : callable(kind: str, **payload)
        Thread-safe callback to post events to the GUI.
        Event kinds: rec_text, rec_status, rec_error, rec_level, rec_stopped.
    language : str
        Language code (e.g., "he", "en").
    model_spec : str
        HuggingFace repo ID or local path for faster-whisper model.
    device : str
        "cuda", "cpu", or "auto".
    compute_type : str
        "float16", "int8", "auto", or "default".
    """

    def __init__(
        self,
        event_callback: Callable,
        language: str,
        model_spec: str,
        device: str = "auto",
        compute_type: str = "auto",
    ):
        self._event = event_callback
        self._language = language
        self._model_spec = model_spec
        self._device_pref = device
        self._compute_type_pref = compute_type

        self._model = None
        self._vad_model = None
        self._vad_iterator = None
        self._stream = None

        self._audio_queue: "queue.Queue[Optional[np.ndarray]]" = queue.Queue()
        self._transcribe_queue: "queue.Queue[Optional[np.ndarray]]" = queue.Queue()

        # Speech segments handed to the transcriber and not yet finished.
        # Stop reads it to tell a sentence on its way from a thread that has
        # not got past loading a model, which owes the user no sentence.
        self._pending_lock = threading.Lock()
        self._pending_segments = 0
        # Set when Stop has told the user a sentence is still coming. That
        # line stays up until the sentence lands, so whoever delivers the
        # last one takes it down again.
        self._sentence_promised = threading.Event()

        self._stop_flag = threading.Event()
        self._recording = False
        # rec_stopped releases the GUI's lock and drops its reference to
        # this recorder, so exactly one is posted per session: both worker
        # threads can fail, and each would otherwise announce the end.
        self._ended = threading.Event()

        # "Recording — speak now" is only truthful once BOTH the mic is
        # capturing and the transcription model is loaded; whichever thread
        # finishes second posts it.
        self._mic_ready = threading.Event()
        self._model_ready = threading.Event()

        # Watchdog state for a microphone that stops delivering. None until
        # the stream opens, so nothing is reported before it ever ran.
        self._mic_last_chunk: Optional[float] = None
        # When the stall was last announced, and the only record that there
        # is one: back to None the moment audio arrives.
        self._mic_stall_reported_at: Optional[float] = None

        self._vad_thread: Optional[threading.Thread] = None
        self._transcribe_thread: Optional[threading.Thread] = None

    @property
    def _mic_stalled(self) -> bool:
        """Whether the microphone is in a stall that has been reported.

        Derived from the one field rather than kept beside it: the watchdog,
        the capture loop and the transcribe thread all read this, and two
        fields holding one fact can disagree.
        """
        return self._mic_stall_reported_at is not None

    @property
    def _sentence_in_flight(self) -> bool:
        """Whether a speech segment is queued for the transcriber or in it.

        Counted as segments are handed over rather than measured from the
        queue, because the segment being transcribed right now has already
        left the queue and is exactly the one Stop has to wait for.
        """
        with self._pending_lock:
            return self._pending_segments > 0

    def _queue_segment(self, audio: np.ndarray) -> None:
        """Hand one speech segment to the transcriber, counting it in.

        Counted before the put, so the segment is never briefly invisible to
        a Stop arriving between the two.
        """
        with self._pending_lock:
            self._pending_segments += 1
        self._transcribe_queue.put(audio)

    def is_recording(self) -> bool:
        return self._recording

    def _fail(self, code: str, **params: object) -> None:
        """Report a start-up failure and end the session.

        Both setup paths run on their own thread, so the GUI never learns
        from a raised exception that the session died. Only ``rec_stopped``
        releases the recording lock, and without it the batch Start button and
        the "Identify speakers" box stay frozen by a recording that never
        began. The error is posted first so the status label is already
        showing the error colour when ``rec_stopped`` arrives; that handler
        keeps an error on screen rather than replacing it.

        Only the first caller announces the end. The error itself is always
        reported, because the two threads fail for different reasons and both
        are worth saying.
        """
        self._recording = False
        self._event(kind="rec_error", code=code, **params)
        if not self._ended.is_set():
            self._ended.set()
            self._event(kind="rec_stopped")

    def start(self) -> None:
        """Start recording, VAD, and transcription threads."""
        if self._recording:
            return

        self._stop_flag.clear()
        self._mic_ready.clear()
        self._model_ready.clear()
        self._ended.clear()
        self._recording = True

        # Clear queues
        while not self._audio_queue.empty():
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                break
        while not self._transcribe_queue.empty():
            try:
                self._transcribe_queue.get_nowait()
            except queue.Empty:
                break
        # The count of segments on their way belongs with the queue it
        # describes: a new session begins owing the user no sentence.
        with self._pending_lock:
            self._pending_segments = 0

        # Start threads in order: transcriber first (so it's ready), then VAD, then audio
        self._transcribe_thread = threading.Thread(
            target=self._transcribe_thread_func, daemon=True, name="rec-transcribe"
        )
        self._transcribe_thread.start()

        self._vad_thread = threading.Thread(
            target=self._vad_thread_func, daemon=True, name="rec-vad"
        )
        self._vad_thread.start()

        # Audio stream starts inside VAD thread after VAD model is loaded
        # (sounddevice callback pushes to _audio_queue)

    def stop(self, wait: bool = True) -> None:
        """Stop recording and shut down all threads.

        wait=False skips joining the worker threads — used on window close,
        where joining on the Tk main thread would freeze the closing GUI
        (the threads are daemons; process exit reaps them).

        A join that times out is announced when a segment is still on its
        way: rec_stopped hands the panel back to the user, who would
        otherwise copy or save a transcript one sentence short of what they
        said, with that sentence appearing a moment later. A thread still
        loading a model has no segment to deliver and is passed over in
        silence, and a session an error already ended keeps that error.
        """
        if not self._recording:
            return

        self._stop_flag.set()

        # Stop sounddevice stream
        self._close_stream()

        # Wake the VAD thread; it flushes the in-progress utterance in its
        # finally block and only THEN forwards the sentinel to the
        # transcriber. Putting a transcribe sentinel here would jump the
        # queue ahead of that flush and drop the user's last sentence.
        self._audio_queue.put(None)

        timed_out = False
        if wait:
            for t in (self._vad_thread, self._transcribe_thread):
                if t is not None and t.is_alive():
                    t.join(timeout=STOP_JOIN_SECONDS)
                    if t.is_alive():
                        timed_out = True
                        logger.warning("Recorder thread %s still running after "
                                       "%.0f s", t.name, STOP_JOIN_SECONDS)

        self._recording = False
        if self._ended.is_set():
            # A start-up failure already ended this session and its message
            # is on the panel, explaining why no text arrived. Nothing said
            # here outranks it, and the panel is already back with the user.
            return
        # Both joins cover their thread's whole life, setup included: loading
        # the VAD model, or fetching the transcription model, each outlast the
        # join on their own. Neither owes the user a sentence, so only a
        # segment actually in flight earns the notice — and only that notice
        # is worth holding "Recording stopped" back for.
        unfinished = timed_out and self._sentence_in_flight
        if unfinished:
            self._sentence_promised.set()
            self._event(kind="rec_status", code="finishing_sentence")
        if not self._ended.is_set():
            self._ended.set()
            self._event(kind="rec_stopped", finished=not unfinished)

    # ------------------------------------------------------------------
    # Audio capture (runs in sounddevice's own callback thread)
    # ------------------------------------------------------------------

    def _audio_callback(self, indata, frames, time_info, status):
        """Called by sounddevice for each audio chunk."""
        if status:
            logger.debug("sounddevice status: %s", status)
        # Copy data — sounddevice reuses the buffer
        self._audio_queue.put(indata[:, 0].copy())

    def _check_for_stalled_mic(self) -> None:
        """Say so while the microphone is delivering no audio.

        Repeated rather than said once: the transcription thread posts its own
        status whenever a segment finishes, which lands on the same label, so
        a single announcement can be painted over seconds later and the panel
        goes back to offering to listen. Saying it again on an interval means
        the last word belongs to whichever is still true.

        The session is left running deliberately — the usual cause is a device
        unplugged for a moment, and ending it would throw away the text
        already dictated.
        """
        if self._mic_last_chunk is None:
            return
        now = time.monotonic()
        if now - self._mic_last_chunk < MIC_STALL_SECONDS:
            return
        if (self._mic_stall_reported_at is not None
                and now - self._mic_stall_reported_at < MIC_STALL_REPEAT_SECONDS):
            return
        first = self._mic_stall_reported_at is None
        self._mic_stall_reported_at = now
        if first:
            logger.warning("No audio from the microphone for %.0f s",
                           MIC_STALL_SECONDS)
        self._event(kind="rec_error", code="mic_stalled")

    def _note_audio_arrived(self) -> None:
        """Record that the stream is alive, and say so if it had stopped.

        The recovery line is the same one the start-up path chooses between:
        "speak now" is only truthful once the transcription model is loaded,
        and a stall can outlast a slow first load.
        """
        self._mic_last_chunk = time.monotonic()
        if self._mic_stalled:
            self._mic_stall_reported_at = None
            logger.info("The microphone is delivering audio again")
            self._event(kind="rec_status",
                        code="speak_now" if self._model_ready.is_set()
                        else "model_preparing")

    # ------------------------------------------------------------------
    # VAD thread: detect speech boundaries, accumulate speech buffer
    # ------------------------------------------------------------------

    def _vad_thread_func(self) -> None:
        try:
            self._event(kind="rec_status", code="vad_loading")
            self._load_vad()
            if self._stop_flag.is_set():
                # Model load already failed (or Stop arrived) — never open
                # the microphone at all.
                self._transcribe_queue.put(None)
                return
            self._event(kind="rec_status", code="mic_starting")
            self._start_audio_stream()
            self._mic_ready.set()
            if self._model_ready.is_set():
                self._event(kind="rec_status", code="speak_now")
            else:
                # The transcriber posts "speak now" once the model is loaded;
                # claiming it earlier invites dictation that is only heard,
                # not yet transcribed.
                self._event(kind="rec_status", code="model_preparing")
        except Exception as e:
            logger.error("Recording setup failed: %s", e, exc_info=True)
            self._stop_flag.set()
            self._close_stream()
            self._transcribe_queue.put(None)
            self._fail("setup_failed", error=str(e))
            return

        speech_buffer = []
        speech_active = False
        speech_samples = 0
        # Rolling pre-speech context: Silero reports 'start' only after its
        # trigger window, so without a pre-roll the first ~0.2 s of every
        # utterance was cut off (speech_pad_ms cannot restore audio that was
        # never buffered). 8 chunks x 32 ms = 256 ms.
        preroll = collections.deque(maxlen=8)

        try:
            while not self._stop_flag.is_set():
                try:
                    chunk = self._audio_queue.get(timeout=0.5)
                except queue.Empty:
                    # A microphone unplugged mid-session stops delivering
                    # without raising anything, and the panel went on saying
                    # "speak now" over a stream that had gone quiet for good.
                    self._check_for_stalled_mic()
                    continue

                if chunk is None:
                    break

                # Only real audio counts as the stream being alive; the
                # sentinel above is Stop, not a microphone coming back.
                self._note_audio_arrived()

                # Compute RMS for level meter
                rms = float(np.sqrt(np.mean(chunk ** 2)))
                # Convert to 0-1 range (speech typically 0.01-0.3 RMS)
                level = min(1.0, rms / 0.15)
                self._event(kind="rec_level", level=level)

                preroll.append(chunk)

                # Feed chunk to VAD
                import torch
                chunk_tensor = torch.from_numpy(chunk).float()
                result = self._vad_iterator(chunk_tensor, return_seconds=False)

                if result is not None:
                    if "start" in result:
                        speech_active = True
                        # Seed with the pre-roll (minus the current chunk —
                        # the append below adds it) so the first syllables
                        # of the utterance are not clipped.
                        speech_buffer = list(preroll)[:-1]
                        speech_samples = sum(len(c) for c in speech_buffer)
                    elif "end" in result:
                        if speech_active and speech_samples >= int(MIN_SPEECH_SECONDS * SAMPLE_RATE):
                            # Speech ended — send buffer for transcription
                            full_audio = np.concatenate(speech_buffer)
                            self._queue_segment(full_audio)
                        speech_active = False
                        speech_buffer.clear()
                        speech_samples = 0

                if speech_active:
                    speech_buffer.append(chunk)
                    speech_samples += len(chunk)

                    # Force-transcribe if speech is too long without a pause
                    if speech_samples >= int(MAX_SPEECH_SECONDS * SAMPLE_RATE):
                        full_audio = np.concatenate(speech_buffer)
                        self._queue_segment(full_audio)
                        speech_buffer.clear()
                        speech_samples = 0
                        # Leave speech mode along with the VAD's own reset.
                        # Silero only reports "end" for a run it reported
                        # "start" for, so staying active across the reset
                        # means a speaker who stops here is never noticed:
                        # silence accumulates to the next force-flush and is
                        # transcribed, indefinitely. The pre-roll covers the
                        # re-trigger delay if they keep talking.
                        speech_active = False
                        self._vad_iterator.reset_states()

        except Exception as e:
            logger.error("VAD thread error: %s", e, exc_info=True)
            self._event(kind="rec_error", code="vad_error", error=str(e))
        finally:
            # The mic must never outlive this thread: when the transcriber's
            # model load fails it only sets stop_flag — without this close,
            # the stream stays open and the audio queue grows unbounded.
            self._close_stream()
            # Flush remaining speech buffer on stop
            if speech_active and speech_buffer and speech_samples >= int(MIN_SPEECH_SECONDS * SAMPLE_RATE):
                full_audio = np.concatenate(speech_buffer)
                self._queue_segment(full_audio)
            # Signal transcriber to finish
            self._transcribe_queue.put(None)

    def _load_vad(self) -> None:
        """Load Silero VAD model."""
        from silero_vad import load_silero_vad, VADIterator
        self._vad_model = load_silero_vad()
        self._vad_iterator = VADIterator(
            self._vad_model,
            threshold=0.5,
            sampling_rate=SAMPLE_RATE,
            min_silence_duration_ms=500,
            speech_pad_ms=100,
        )

    def _close_stream(self) -> None:
        """Stop and close the mic stream; tolerates concurrent closers."""
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                logger.debug("Error closing audio stream", exc_info=True)

    def _start_audio_stream(self) -> None:
        """Start the sounddevice input stream."""
        import sounddevice as sd
        try:
            self._stream = sd.InputStream(
                channels=1,
                samplerate=SAMPLE_RATE,
                dtype=np.float32,
                blocksize=CHUNK_SAMPLES,
                callback=self._audio_callback,
            )
            self._stream.start()
            # The watchdog clock starts with the stream, not with the session:
            # model loading can take a minute and delivers no audio.
            self._mic_last_chunk = time.monotonic()
            self._mic_stall_reported_at = None
        except sd.PortAudioError as e:
            raise RuntimeError(
                f"Could not open microphone: {e}\n\n"
                "Check that a microphone is connected and that HebrewScribe "
                f"has microphone permission in {privacy_settings_name()}."
            ) from e

    # ------------------------------------------------------------------
    # Transcription thread: transcribe speech segments
    # ------------------------------------------------------------------

    def _transcribe_thread_func(self) -> None:
        try:
            self._event(kind="rec_status", code="model_loading")
            self._load_transcription_model()
        except Exception as e:
            logger.error("Model loading failed: %s", e, exc_info=True)
            self._stop_flag.set()
            self._fail("model_load_failed", error=str(e))
            return

        self._model_ready.set()
        if self._mic_ready.is_set() and not self._stop_flag.is_set():
            self._event(kind="rec_status", code="speak_now")

        try:
            # Drain until the sentinel — never exit on stop_flag: segments
            # queued (or flushed by the VAD thread's finally) before Stop
            # must still be transcribed, or the last sentence is lost.
            while True:
                try:
                    audio_buffer = self._transcribe_queue.get(timeout=1.0)
                except queue.Empty:
                    continue

                if audio_buffer is None:
                    break

                # Transcribe the speech segment
                self._event(kind="rec_status", code="transcribing")
                delivered = False
                try:
                    language = None if self._language == "auto" else self._language
                    segments_iter, info = self._model.transcribe(
                        audio_buffer,
                        language=language,
                        beam_size=1,
                        vad_filter=False,  # VAD already applied
                        condition_on_previous_text=False,
                    )
                    texts = []
                    for seg in segments_iter:
                        text = seg.text.strip()
                        if text:
                            texts.append(text)

                    full_text = " ".join(texts)
                    if full_text:
                        self._event(kind="rec_text", text=full_text, language=self._language)

                except Exception as e:
                    logger.error("Transcription error: %s", e, exc_info=True)
                    self._event(kind="rec_error", code="transcribe_error",
                                error=str(e))
                else:
                    delivered = True
                    # Only after a successful segment — an error status must
                    # stay visible until the next segment succeeds. And never
                    # while the microphone is delivering nothing: this lands
                    # on the same label as the stall report, and offering to
                    # listen over a dead stream is the thing being fixed.
                    if (self._recording and not self._stop_flag.is_set()
                            and not self._mic_stalled):
                        self._event(kind="rec_status", code="speak_now")
                finally:
                    # Pairs the count taken when the segment was queued: it
                    # stops being on its way whether it transcribed or failed.
                    with self._pending_lock:
                        self._pending_segments -= 1
                        was_last = self._pending_segments <= 0
                    # Stopping said this sentence was still coming, and the
                    # panel has been holding that line open for it. It has
                    # arrived, so the line goes and the session reads as over.
                    if (delivered and was_last
                            and self._sentence_promised.is_set()):
                        self._sentence_promised.clear()
                        self._event(kind="rec_status", code="stopped")

        except Exception as e:
            logger.error("Transcribe thread error: %s", e, exc_info=True)
            self._event(kind="rec_error", code="thread_error", error=str(e))

    def _load_transcription_model(self) -> None:
        """Load faster-whisper model for transcription."""
        import faster_whisper

        device = self._device_pref
        if device == "auto":
            device = "cuda" if cuda_available() else "cpu"

        compute_type = self._compute_type_pref
        if compute_type == "auto":
            compute_type = "float16" if device == "cuda" else "int8"

        # Pre-download if hub ID
        model_path = self._model_spec
        _spec = self._model_spec
        if is_hub_repo_id(_spec):
            from huggingface_hub import snapshot_download

            from hebrewscribe.core.worker import (
                CT2_ALLOW_PATTERNS, make_progress_tqdm, probe_model_cache)

            # A model already on disk is loaded from where it lies. Asking
            # the hub about one costs a round-trip that a session with no
            # network waits out in full, and the status line it needs in
            # order to ask says the model is downloading when it is not.
            cached, _detail = probe_model_cache(_spec)
            if cached is not None:
                model_path = cached
            else:
                self._event(kind="rec_status", code="downloading", spec=_spec)

                def _report(downloaded, total, _desc):
                    # Percent rather than bytes: this is a one-line status
                    # label, not the batch panel's progress bar. The figure
                    # comes from the shared helper, so every download in the
                    # app rounds the same way and refuses the same
                    # unknowable totals.
                    pct = download_percent(downloaded, total)
                    if pct is not None:
                        self._event(kind="rec_status", code="downloading",
                                    percent=pct)

                # tqdm_class is required, not cosmetic: huggingface_hub's own
                # bar writes to sys.stderr, which the packaged app does not
                # have.
                model_path = snapshot_download(
                    repo_id=_spec, allow_patterns=CT2_ALLOW_PATTERNS,
                    tqdm_class=make_progress_tqdm(_report))

        logger.info("Recording: loading model %s (device=%s, compute=%s)",
                     self._model_spec, device, compute_type)
        self._model = faster_whisper.WhisperModel(
            model_path, device=device, compute_type=compute_type
        )
