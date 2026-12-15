"""Local non-blocking PCM audio playback with instant cancellation."""

from __future__ import annotations

import logging
import threading
from typing import Any

import numpy as np

from nexa.core.exceptions import SynthesisError
from nexa.voice.audio_capture import resample_int16_mono
from nexa.voice.base import AudioSynthesisResult

logger = logging.getLogger(__name__)


class SoundDevicePlayer:
    """Plays synthesized mono Int16 PCM buffers through local speakers."""

    def __init__(self, *, sd_module: Any | None = None) -> None:
        self._sd = sd_module
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._active_stream: Any | None = None

    def _get_sd(self) -> Any:
        if self._sd is not None:
            return self._sd
        try:
            import sounddevice as sd

            self._sd = sd
            return sd
        except Exception as exc:  # noqa: BLE001
            raise SynthesisError(
                f"Audio playback backend 'sounddevice' is unavailable: {exc}"
            ) from exc

    @property
    def is_playing(self) -> bool:
        """Return whether audio playback is currently active."""
        with self._lock:
            return self._active_stream is not None

    def play_pcm(
        self,
        audio: AudioSynthesisResult,
        cancel_event: threading.Event | None = None,
    ) -> None:
        """Play synthesized PCM audio in small blocks for fast stop responsiveness."""
        if len(audio.pcm_int16) < 2:
            return
        if cancel_event is not None and cancel_event.is_set():
            return

        sd = self._get_sd()
        self._stop_event.clear()

        play_rate, out_channels, device_name = self._resolve_output_format(
            sd,
            audio.sample_rate,
            audio.channels,
        )
        pcm_bytes = (
            resample_int16_mono(audio.pcm_int16, audio.sample_rate, play_rate)
            if play_rate != audio.sample_rate
            else audio.pcm_int16
        )
        usable_len = len(pcm_bytes) - (len(pcm_bytes) % 2)
        mono = np.frombuffer(pcm_bytes[:usable_len], dtype=np.int16).reshape(-1, 1)

        if out_channels >= 2 and audio.channels == 1:
            samples = np.repeat(mono, 2, axis=1)
            stream_channels = 2
        else:
            samples = mono
            stream_channels = audio.channels

        block_size = max(512, play_rate // 25)  # ~40 ms blocks for fast stop
        logger.info(
            "Playing %s bytes via '%s' (%sHz, %sch)",
            len(pcm_bytes),
            device_name,
            play_rate,
            stream_channels,
        )

        stream = None
        cancelled = False
        try:
            stream = sd.OutputStream(
                channels=stream_channels,
                samplerate=play_rate,
                dtype="int16",
                blocksize=block_size,
            )
            with self._lock:
                self._active_stream = stream
            stream.start()

            for offset in range(0, len(samples), block_size):
                if self._stop_event.is_set() or (
                    cancel_event is not None and cancel_event.is_set()
                ):
                    cancelled = True
                    break
                chunk = samples[offset : offset + block_size]
                stream.write(chunk)

            if not cancelled and not self._stop_event.is_set():
                # Short trailing silence lets Windows MME/DirectSound drain cleanly.
                tail_frames = max(256, play_rate // 8)
                stream.write(np.zeros((tail_frames, stream_channels), dtype=np.int16))
        except Exception as exc:  # noqa: BLE001
            if not self._stop_event.is_set() and (
                cancel_event is None or not cancel_event.is_set()
            ):
                raise SynthesisError(f"Audio playback failed: {exc}") from exc
        finally:
            with self._lock:
                self._active_stream = None
            if stream is not None:
                try:
                    if (
                        cancelled
                        or self._stop_event.is_set()
                        or (cancel_event is not None and cancel_event.is_set())
                    ):
                        abort_fn = getattr(stream, "abort", None)
                        if abort_fn is not None:
                            abort_fn()
                        else:
                            stream.stop()
                    else:
                        stream.stop()
                except Exception:  # noqa: BLE001
                    pass
                try:
                    stream.close()
                except Exception:  # noqa: BLE001
                    pass

    @staticmethod
    def _resolve_output_format(
        sd: Any,
        desired_rate: int,
        source_channels: int,
    ) -> tuple[int, int, str]:
        device_name = "default"
        max_channels = source_channels
        default_rate = desired_rate

        try:
            default_out = sd.query_devices(kind="output")
            if isinstance(default_out, dict):
                device_name = str(default_out.get("name", "default"))
                max_channels = max(1, int(default_out.get("max_output_channels", source_channels)))
                default_rate = int(float(default_out.get("default_samplerate", desired_rate)))
        except Exception:  # noqa: BLE001
            pass

        target_channels = 2 if max_channels >= 2 and source_channels == 1 else source_channels
        check_fn = getattr(sd, "check_output_settings", None)
        if check_fn is None:
            return desired_rate, target_channels, device_name

        for rate, ch in (
            (desired_rate, target_channels),
            (default_rate, target_channels),
            (desired_rate, source_channels),
            (default_rate, source_channels),
        ):
            try:
                check_fn(channels=ch, samplerate=rate, dtype="int16")
                return rate, ch, device_name
            except Exception:  # noqa: BLE001
                continue

        return default_rate, target_channels, device_name

    def stop(self) -> None:
        """Stop active playback immediately."""
        self._stop_event.set()
        with self._lock:
            stream = self._active_stream
        if stream is not None:
            try:
                abort_fn = getattr(stream, "abort", None)
                if abort_fn is not None:
                    abort_fn()
                else:
                    stream.stop()
            except Exception:  # noqa: BLE001
                pass

    def close(self) -> None:
        """Release playback resources safely."""
        self.stop()
