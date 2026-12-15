"""Local in-memory microphone capture with RMS metering and silence detection."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Any

import numpy as np

from nexa.core.exceptions import MicrophoneUnavailableError
from nexa.voice.base import AudioDeviceInfo, RecordedAudio

logger = logging.getLogger(__name__)


def compute_rms_int16(pcm_bytes: bytes) -> float:
    """Compute normalized RMS energy in [0.0, 1.0] for mono Int16 PCM bytes."""
    if len(pcm_bytes) < 2:
        return 0.0
    usable_len = len(pcm_bytes) - (len(pcm_bytes) % 2)
    samples = np.frombuffer(pcm_bytes[:usable_len], dtype=np.int16).astype(np.float32)
    if samples.size == 0:
        return 0.0
    rms = float(np.sqrt(np.mean(np.square(samples / 32768.0))))
    return min(1.0, max(0.0, rms))


def resample_int16_mono(pcm_bytes: bytes, src_rate: int, dst_rate: int) -> bytes:
    """Resample mono Int16 PCM bytes using linear interpolation when rates differ."""
    if src_rate <= 0 or dst_rate <= 0 or src_rate == dst_rate or len(pcm_bytes) < 2:
        return pcm_bytes
    usable_len = len(pcm_bytes) - (len(pcm_bytes) % 2)
    samples = np.frombuffer(pcm_bytes[:usable_len], dtype=np.int16).astype(np.float32)
    if samples.size < 2:
        return pcm_bytes
    dst_count = max(1, int(round(samples.size * (dst_rate / src_rate))))
    src_positions = np.linspace(0.0, float(samples.size - 1), num=samples.size)
    dst_positions = np.linspace(0.0, float(samples.size - 1), num=dst_count)
    resampled = np.interp(dst_positions, src_positions, samples)
    return np.clip(np.round(resampled), -32768, 32767).astype(np.int16).tobytes()


def is_silence(
    audio: RecordedAudio,
    *,
    rms_threshold: float = 0.012,
    min_duration_seconds: float = 0.25,
) -> bool:
    """Return True if captured audio is too short or below speech energy threshold."""
    if audio.duration_seconds < min_duration_seconds or len(audio.pcm_int16) < 2:
        return True
    return audio.peak_rms < rms_threshold and audio.mean_rms < (rms_threshold * 0.7)


class SoundDeviceCapture:
    """Explicit user-triggered microphone recorder backed by sounddevice."""

    def __init__(
        self,
        *,
        max_record_seconds: int = 60,
        target_sample_rate: int = 16000,
        sd_module: Any | None = None,
    ) -> None:
        self._max_record_seconds = max(5, min(60, int(max_record_seconds)))
        self._target_sample_rate = target_sample_rate
        self._sd = sd_module
        self._lock = threading.RLock()
        self._stream: Any | None = None
        self._chunks: list[bytes] = []
        self._rms_values: list[float] = []
        self._capture_rate = target_sample_rate
        self._total_frames = 0
        self._max_frames = target_sample_rate * self._max_record_seconds
        self._on_level: Callable[[float], None] | None = None
        self._on_max_duration: Callable[[], None] | None = None
        self._max_triggered = False

    def _get_sd(self) -> Any:
        if self._sd is not None:
            return self._sd
        try:
            import sounddevice as sd

            self._sd = sd
            return sd
        except Exception as exc:  # noqa: BLE001
            raise MicrophoneUnavailableError(
                f"Audio capture backend 'sounddevice' is unavailable: {exc}"
            ) from exc

    def list_input_devices(self) -> list[AudioDeviceInfo]:
        """Enumerate available microphone input devices."""
        sd = self._get_sd()
        try:
            raw_devices = sd.query_devices()
        except Exception as exc:  # noqa: BLE001
            raise MicrophoneUnavailableError(f"Could not query audio devices: {exc}") from exc

        devices: list[AudioDeviceInfo] = []
        for idx, dev in enumerate(raw_devices):
            channels = int(dev.get("max_input_channels", 0))
            if channels <= 0:
                continue
            devices.append(
                AudioDeviceInfo(
                    index=idx,
                    name=str(dev.get("name", f"Input {idx}")),
                    max_input_channels=channels,
                    default_sample_rate=int(float(dev.get("default_samplerate", 16000))),
                )
            )
        return devices

    def start(
        self,
        *,
        device_index: int | None = None,
        sample_rate: int = 16000,
        on_level: Callable[[float], None] | None = None,
        on_max_duration: Callable[[], None] | None = None,
    ) -> None:
        """Open and start microphone capture after validating device availability."""
        with self._lock:
            if self._stream is not None:
                raise MicrophoneUnavailableError("Microphone recording is already active.")

            sd = self._get_sd()
            inputs = self.list_input_devices()
            if not inputs:
                raise MicrophoneUnavailableError(
                    "No microphone input device was found on this system."
                )

            if device_index is not None and all(d.index != device_index for d in inputs):
                raise MicrophoneUnavailableError(
                    f"Selected microphone device (#{device_index}) is no longer available."
                )

            self._chunks = []
            self._rms_values = []
            self._total_frames = 0
            self._max_triggered = False
            self._on_level = on_level
            self._on_max_duration = on_max_duration
            self._target_sample_rate = sample_rate

            chosen_rate = self._resolve_supported_rate(sd, device_index, sample_rate, inputs)
            self._capture_rate = chosen_rate
            self._max_frames = chosen_rate * self._max_record_seconds

            try:
                stream = sd.InputStream(
                    device=device_index,
                    channels=1,
                    samplerate=chosen_rate,
                    dtype="int16",
                    blocksize=max(256, chosen_rate // 20),
                    callback=self._audio_callback,
                )
                stream.start()
                self._stream = stream
                logger.info(
                    "Microphone capture started (device=%s, rate=%sHz, max=%ss)",
                    device_index,
                    chosen_rate,
                    self._max_record_seconds,
                )
            except Exception as exc:  # noqa: BLE001
                self._stream = None
                raise MicrophoneUnavailableError(
                    f"Could not open microphone stream (check Windows mic permissions): {exc}"
                ) from exc

    def _resolve_supported_rate(
        self,
        sd: Any,
        device_index: int | None,
        desired_rate: int,
        inputs: list[AudioDeviceInfo],
    ) -> int:
        check_fn = getattr(sd, "check_input_settings", None)
        if check_fn is None:
            return desired_rate
        try:
            check_fn(device=device_index, channels=1, samplerate=desired_rate, dtype="int16")
            return desired_rate
        except Exception:  # noqa: BLE001
            fallback_rate = inputs[0].default_sample_rate
            for dev in inputs:
                if device_index is not None and dev.index == device_index:
                    fallback_rate = dev.default_sample_rate
                    break
            return fallback_rate

    def _audio_callback(
        self,
        indata: Any,
        frames: int,
        _time_info: Any,
        _status: Any,
    ) -> None:
        arr = np.asarray(indata, dtype=np.int16).reshape(-1)
        if arr.size == 0:
            return
        chunk_bytes = arr.tobytes()
        rms = compute_rms_int16(chunk_bytes)

        fire_max = False
        with self._lock:
            if self._stream is None:
                return
            remaining = self._max_frames - self._total_frames
            if remaining <= 0:
                return
            if frames > remaining:
                arr = arr[:remaining]
                chunk_bytes = arr.tobytes()
                frames = int(arr.size)
            self._chunks.append(chunk_bytes)
            self._rms_values.append(rms)
            self._total_frames += frames
            if self._total_frames >= self._max_frames and not self._max_triggered:
                self._max_triggered = True
                fire_max = True

        if self._on_level is not None:
            self._on_level(rms)
        if fire_max and self._on_max_duration is not None:
            self._on_max_duration()

    def stop(self) -> RecordedAudio:
        """Stop capture and return normalized 16kHz mono PCM audio in memory."""
        with self._lock:
            self._close_stream_locked()
            raw_pcm = b"".join(self._chunks)
            capture_rate = self._capture_rate
            rms_values = list(self._rms_values)
            self._chunks = []
            self._rms_values = []
            self._total_frames = 0

        if capture_rate != self._target_sample_rate and raw_pcm:
            pcm_out = resample_int16_mono(raw_pcm, capture_rate, self._target_sample_rate)
            final_rate = self._target_sample_rate
        else:
            pcm_out = raw_pcm
            final_rate = capture_rate

        duration = (len(pcm_out) / 2) / max(1, final_rate)
        peak_rms = max(rms_values) if rms_values else 0.0
        mean_rms = float(sum(rms_values) / len(rms_values)) if rms_values else 0.0
        return RecordedAudio(
            pcm_int16=pcm_out,
            sample_rate=final_rate,
            channels=1,
            duration_seconds=duration,
            peak_rms=peak_rms,
            mean_rms=mean_rms,
        )

    def cancel(self) -> None:
        """Abort capture immediately and discard all buffered audio."""
        with self._lock:
            self._close_stream_locked()
            self._chunks = []
            self._rms_values = []
            self._total_frames = 0

    def close(self) -> None:
        """Release capture resources safely."""
        self.cancel()

    def _close_stream_locked(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
            except Exception:  # noqa: BLE001
                pass
            try:
                self._stream.close()
            except Exception:  # noqa: BLE001
                pass
            self._stream = None
