"""Half-duplex voice manager coordinating capture, STT, TTS, and playback."""

from __future__ import annotations

import logging
import queue
import sys
import threading
import time
from collections.abc import Callable

from nexa.core.config import VoiceConfig
from nexa.core.exceptions import SynthesisError, TranscriptionError, VoiceError
from nexa.security.permissions import CapabilityTier, PermissionGate
from nexa.voice.audio_capture import SoundDeviceCapture, is_silence
from nexa.voice.audio_playback import SoundDevicePlayer
from nexa.voice.base import (
    AudioCapture,
    AudioDeviceInfo,
    AudioPlayer,
    RecordedAudio,
    STTEngine,
    TTSEngine,
)
from nexa.voice.stt_faster_whisper import FasterWhisperSTT
from nexa.voice.tts_piper import PiperTTS
from nexa.voice.tts_sapi import SapiTTS

logger = logging.getLogger(__name__)


def _is_qt_gui_thread() -> bool:
    """Return True when invoked on the active Qt GUI main thread."""
    qt_core = sys.modules.get("PySide6.QtCore")
    if qt_core is None:
        return False
    app_cls = getattr(qt_core, "QCoreApplication", None)
    qthread_cls = getattr(qt_core, "QThread", None)
    if app_cls is None or qthread_cls is None:
        return False
    app = app_cls.instance()
    return app is not None and qthread_cls.currentThread() == app.thread()


class VoiceManager:
    """Thread-safe half-duplex voice orchestrator with lazy model lifecycle."""

    def __init__(
        self,
        config: VoiceConfig,
        *,
        permission_gate: PermissionGate | None = None,
        capture: AudioCapture | None = None,
        player: AudioPlayer | None = None,
        stt_engine: STTEngine | None = None,
        tts_engine: TTSEngine | None = None,
        fallback_tts_engine: TTSEngine | None = None,
    ) -> None:
        self._config = config
        self._gate = permission_gate or PermissionGate()
        self._capture = capture or SoundDeviceCapture(
            max_record_seconds=config.max_record_seconds,
            target_sample_rate=config.sample_rate,
        )
        self._player = player or SoundDevicePlayer()
        self._stt = stt_engine or FasterWhisperSTT(
            config.models_dir,
            model_name=config.stt_model,
            device=config.stt_device,
            compute_type=config.stt_compute_type,
        )
        self._tts = tts_engine or PiperTTS(
            config.models_dir,
            default_voice=config.tts_voice,
        )
        self._fallback_tts = fallback_tts_engine or SapiTTS()

        self._lock = threading.RLock()
        self._audio_io_lock = threading.Lock()
        self._is_recording = False
        self._is_speaking = False
        self._muted = not config.voice_response_enabled
        self._speech_speed = config.speech_speed
        self._language = config.language
        self._input_device_index = config.input_device_index
        self._last_used_monotonic = time.monotonic()

        self._speech_cancel = threading.Event()
        self._speech_queue: queue.Queue[str | None] = queue.Queue()
        self._speech_thread: threading.Thread | None = None
        self._speech_generation = 0

    @property
    def config(self) -> VoiceConfig:
        """Return initial VoiceConfig."""
        return self._config

    @property
    def is_recording(self) -> bool:
        """Return True while microphone capture is active."""
        with self._lock:
            return self._is_recording

    @property
    def is_speaking(self) -> bool:
        """Return True while TTS synthesis/playback is active."""
        with self._lock:
            return self._is_speaking

    @property
    def is_muted(self) -> bool:
        """Return True when text-only (muted TTS) mode is active."""
        with self._lock:
            return self._muted

    @property
    def speech_speed(self) -> float:
        """Return current speech rate multiplier."""
        with self._lock:
            return self._speech_speed

    @property
    def language(self) -> str:
        """Return active language code (e.g. 'en')."""
        with self._lock:
            return self._language

    @property
    def stt_engine(self) -> STTEngine:
        """Return configured STT engine instance."""
        return self._stt

    @property
    def tts_engine(self) -> TTSEngine:
        """Return configured TTS engine instance."""
        return self._tts

    def set_muted(self, muted: bool) -> None:
        """Enable or disable spoken responses; muting stops active playback."""
        with self._lock:
            self._muted = muted
        if muted:
            self.stop_speaking()

    def apply_preferences(
        self,
        *,
        input_device_index: int | None = None,
        stt_model: str | None = None,
        tts_voice: str | None = None,
        speech_speed: float | None = None,
        language: str | None = None,
        muted: bool | None = None,
    ) -> None:
        """Update runtime voice settings cleanly."""
        with self._lock:
            self._input_device_index = input_device_index
            if stt_model and hasattr(self._stt, "set_model_name"):
                self._stt.set_model_name(stt_model)
            if tts_voice and hasattr(self._tts, "set_voice"):
                self._tts.set_voice(tts_voice)
            if speech_speed is not None:
                self._speech_speed = max(0.6, min(1.6, float(speech_speed)))
            if language:
                self._language = language.strip() or "en"
            if muted is not None:
                self._muted = muted
        if muted:
            self.stop_speaking()

    def list_input_devices(self) -> list[AudioDeviceInfo]:
        """Enumerate available microphone input devices."""
        return self._capture.list_input_devices()

    def list_tts_voices(self) -> list[str]:
        """List locally available TTS voices."""
        return self._tts.list_voices()

    def start_recording(
        self,
        *,
        explicit_user_action: bool,
        on_level: Callable[[float], None] | None = None,
        on_max_duration: Callable[[], None] | None = None,
    ) -> None:
        """Activate microphone after explicit permission check and half-duplex stop."""
        self._gate.check(
            "start_microphone",
            CapabilityTier.VOICE_INPUT,
            explicit_user_action=explicit_user_action,
        )

        # Half-duplex guarantee: stop any active speech playback before opening mic.
        self.stop_speaking(wait=not _is_qt_gui_thread())

        with self._lock:
            if self._is_recording:
                return
            start_kwargs: dict[str, object] = {
                "device_index": self._input_device_index,
                "sample_rate": self._config.sample_rate,
                "on_level": on_level,
            }
            if hasattr(self._capture, "_on_max_duration") and on_max_duration is not None:
                start_kwargs["on_max_duration"] = on_max_duration
            self._capture.start(**start_kwargs)  # type: ignore[arg-type]
            self._is_recording = True
            self._last_used_monotonic = time.monotonic()

    def stop_recording(self) -> RecordedAudio:
        """Stop microphone capture and return in-memory PCM buffer."""
        with self._lock:
            if not self._is_recording:
                return RecordedAudio(b"", self._config.sample_rate, 1, 0.0, 0.0, 0.0)
            self._is_recording = False
            self._last_used_monotonic = time.monotonic()
        return self._capture.stop()

    def cancel_recording(self) -> None:
        """Stop recording and discard all captured audio without transcribing."""
        with self._lock:
            self._is_recording = False
        self._capture.cancel()

    def transcribe_audio(
        self,
        audio: RecordedAudio,
        cancel_event: threading.Event | None = None,
    ) -> str:
        """Validate non-silence and run local CPU STT."""
        if cancel_event is not None and cancel_event.is_set():
            return ""
        if is_silence(audio, rms_threshold=self._config.silence_rms_threshold):
            return ""
        self._last_used_monotonic = time.monotonic()
        with self._lock:
            lang = self._language
        return self._stt.transcribe(audio, language=lang, cancel_event=cancel_event).strip()

    def begin_speech_session(
        self,
        *,
        on_error: Callable[[str], None] | None = None,
        on_finished: Callable[[], None] | None = None,
    ) -> None:
        """Start a sequential background TTS consumer for streamed AI sentences."""
        with self._lock:
            if self._muted:
                logger.info("Voice speech session skipped because spoken replies are muted.")
                if on_finished is not None:
                    on_finished()
                return
            if self._is_recording:
                raise VoiceError("Cannot start TTS playback while microphone is recording.")

        self.stop_speaking(wait=not _is_qt_gui_thread())
        with self._lock:
            self._speech_generation += 1
            generation = self._speech_generation
            self._speech_cancel = threading.Event()
            self._speech_queue = queue.Queue()
            self._is_speaking = True
            thread = threading.Thread(
                target=self._speech_worker_loop,
                args=(self._speech_cancel, self._speech_queue, generation, on_error, on_finished),
                name="nexa-tts-worker",
                daemon=True,
            )
            self._speech_thread = thread
            thread.start()

    def enqueue_speech_sentence(self, sentence: str) -> None:
        """Queue a completed sentence for sequential CPU TTS synthesis + playback."""
        clean = sentence.strip()
        if not clean:
            return
        with self._lock:
            if self._muted or not self._is_speaking or self._speech_cancel.is_set():
                return
            self._speech_queue.put(clean)

    def finish_speech_session(self) -> None:
        """Signal that no more sentences will be queued for the current response."""
        with self._lock:
            if self._is_speaking:
                self._speech_queue.put(None)

    def stop_speaking(self, *, wait: bool | None = None) -> None:
        """Stop TTS synthesis/playback immediately; avoid joining on the Qt GUI thread."""
        should_join = (not _is_qt_gui_thread()) if wait is None else bool(wait)
        with self._lock:
            self._speech_generation += 1
            self._speech_cancel.set()
            q = self._speech_queue
            thread = self._speech_thread
            self._is_speaking = False
            self._speech_thread = None
        while not q.empty():
            try:
                q.get_nowait()
            except queue.Empty:
                break
        q.put(None)
        self._player.stop()
        if should_join and thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)

    def _speech_worker_loop(
        self,
        cancel_event: threading.Event,
        speech_queue: queue.Queue[str | None],
        generation: int,
        on_error: Callable[[str], None] | None,
        on_finished: Callable[[], None] | None,
    ) -> None:
        try:
            while not cancel_event.is_set():
                item = speech_queue.get()
                if item is None or cancel_event.is_set():
                    break
                if self.is_recording:
                    break
                self._synthesize_and_play(item, cancel_event)
                self._last_used_monotonic = time.monotonic()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Voice playback error: %s", exc)
            if on_error is not None and not cancel_event.is_set():
                on_error(str(exc))
        finally:
            with self._lock:
                if self._speech_generation == generation:
                    self._is_speaking = False
                    self._speech_thread = None
            if on_finished is not None:
                on_finished()

    def _synthesize_and_play(self, text: str, cancel_event: threading.Event) -> None:
        if cancel_event.is_set() or self.is_recording:
            return
        with self._lock:
            speed = self._speech_speed
        try:
            audio = self._tts.synthesize(text, speed=speed, cancel_event=cancel_event)
        except SynthesisError as primary_exc:
            logger.warning("Primary TTS failed (%s); checking fallback.", primary_exc)
            try:
                audio = self._fallback_tts.synthesize(
                    text,
                    speed=speed,
                    cancel_event=cancel_event,
                )
            except SynthesisError as fallback_exc:
                raise SynthesisError(f"{primary_exc}") from fallback_exc

        if cancel_event.is_set() or self.is_recording or len(audio.pcm_int16) < 2:
            return
        with self._audio_io_lock:
            if cancel_event.is_set() or self.is_recording:
                return
            logger.debug(
                "Speaking synthesized sentence (%s chars, %s bytes).",
                len(text),
                len(audio.pcm_int16),
            )
            self._player.play_pcm(audio, cancel_event=cancel_event)

    def unload_idle_models(self, *, force: bool = False) -> bool:
        """Unload STT/TTS models if idle beyond configured timeout (or forced)."""
        with self._lock:
            if self._is_recording or self._is_speaking:
                return False
            elapsed = time.monotonic() - self._last_used_monotonic
            if not force and elapsed < self._config.idle_unload_seconds:
                return False
        self._stt.unload()
        self._tts.unload()
        self._fallback_tts.unload()
        return True

    def shutdown(self) -> None:
        """Stop recording/playback and unload all voice models safely on exit."""
        self.cancel_recording()
        self.stop_speaking(wait=True)
        self.unload_idle_models(force=True)
        self._capture.close()
        self._player.close()
        logger.info("VoiceManager shut down cleanly.")

    def check_stt_ready_error(self) -> str | None:
        """Helper returning user-friendly message if STT fails to load."""
        try:
            self._stt.load()
            return None
        except TranscriptionError as exc:
            return str(exc)
