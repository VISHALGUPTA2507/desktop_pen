"""Offline neural Text-to-Speech engine backed by Piper (CPU ONNX)."""

from __future__ import annotations

import gc
import logging
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from nexa.core.exceptions import SynthesisError
from nexa.voice.base import AudioSynthesisResult
from nexa.voice.models import (
    DEFAULT_PIPER_VOICES,
    ensure_voice_model_dirs,
    resolve_model_path,
    validate_tts_voice_name,
)

logger = logging.getLogger(__name__)


class PiperTTS:
    """Lazy-loading CPU Piper ONNX TTS engine."""

    def __init__(
        self,
        models_root: Path,
        *,
        default_voice: str = "en_US-lessac-medium",
        voice_loader: Callable[..., Any] | None = None,
        voice_downloader: Callable[[str, Path], str] | None = None,
    ) -> None:
        self._models_root = models_root
        self._current_voice_name = validate_tts_voice_name(default_voice)
        self._voice_loader = voice_loader
        self._voice_downloader = voice_downloader
        self._lock = threading.RLock()
        self._loaded_voice: Any | None = None
        self._loaded_name: str | None = None

    @property
    def engine_name(self) -> str:
        """Return unique TTS engine identifier."""
        return "piper"

    @property
    def current_voice(self) -> str:
        """Return currently configured Piper voice name."""
        return self._current_voice_name

    @property
    def is_loaded(self) -> bool:
        """Return True if a Piper ONNX voice is currently loaded in RAM."""
        with self._lock:
            return self._loaded_voice is not None

    def list_voices(self) -> list[str]:
        """Return approved Piper voices (excluding unverified custom ONNX files)."""
        return list(DEFAULT_PIPER_VOICES)

    def set_voice(self, voice_name: str) -> None:
        """Validate and change active voice name, unloading previous voice if different."""
        clean = validate_tts_voice_name(voice_name)
        if clean == self._current_voice_name:
            return
        with self._lock:
            self._current_voice_name = clean
            if self._loaded_name != clean:
                self.unload()

    def load(
        self,
        voice_name: str | None = None,
        *,
        allow_download: bool = True,
    ) -> None:
        """Lazily load the target validated Piper voice onto CPU."""
        target_voice = validate_tts_voice_name(voice_name or self._current_voice_name)
        with self._lock:
            if self._loaded_voice is not None and self._loaded_name == target_voice:
                return

            _, tts_dir = ensure_voice_model_dirs(self._models_root)
            onnx_path = resolve_model_path(self._models_root, "tts", f"{target_voice}.onnx")
            json_path = resolve_model_path(self._models_root, "tts", f"{target_voice}.onnx.json")

            if not onnx_path.exists() or not json_path.exists():
                if not allow_download:
                    raise SynthesisError(f"Piper voice '{target_voice}' is not installed locally.")
                self._download_voice_files(target_voice, tts_dir)

            loader = self._voice_loader
            if loader is None:
                try:
                    from piper_tts import PiperVoice

                    loader = PiperVoice.load
                except Exception as exc:  # noqa: BLE001
                    raise SynthesisError(f"piper-tts could not be imported: {exc}") from exc

            try:
                logger.info("Loading Piper TTS voice '%s' on CPU...", target_voice)
                self._loaded_voice = loader(
                    onnx_path,
                    config_path=json_path if json_path.exists() else None,
                    use_cuda=False,
                    download_dir=tts_dir,
                )
                self._loaded_name = target_voice
                self._current_voice_name = target_voice
                logger.info("Piper TTS voice '%s' ready.", target_voice)
            except Exception as exc:  # noqa: BLE001
                self._loaded_voice = None
                self._loaded_name = None
                raise SynthesisError(f"Could not load Piper voice '{target_voice}': {exc}") from exc

    def _download_voice_files(self, voice_name: str, tts_dir: Path) -> None:
        downloader = self._voice_downloader
        if downloader is None:
            try:
                from piper_tts.download_voices import download_voice

                downloader = download_voice
            except Exception as exc:  # noqa: BLE001
                raise SynthesisError(
                    f"Piper voice '{voice_name}' is not installed locally and "
                    f"downloader is unavailable: {exc}"
                ) from exc
        try:
            logger.info("Downloading Piper voice '%s' into %s...", voice_name, tts_dir)
            downloader(voice_name, tts_dir)
        except Exception as exc:  # noqa: BLE001
            raise SynthesisError(f"Failed to download Piper voice '{voice_name}': {exc}") from exc

    def unload(self) -> None:
        """Unload Piper voice weights from memory to free RAM."""
        with self._lock:
            if self._loaded_voice is not None:
                self._loaded_voice = None
                self._loaded_name = None
                gc.collect()
                logger.info("Unloaded Piper TTS voice from RAM.")

    def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float = 1.0,
        cancel_event: threading.Event | None = None,
        allow_download: bool = True,
    ) -> AudioSynthesisResult:
        """Synthesize text into mono Int16 PCM bytes on CPU."""
        clean = text.strip()
        if not clean:
            return AudioSynthesisResult(pcm_int16=b"", sample_rate=22050, channels=1)
        if cancel_event is not None and cancel_event.is_set():
            return AudioSynthesisResult(pcm_int16=b"", sample_rate=22050, channels=1)

        target_voice = validate_tts_voice_name(voice or self._current_voice_name)
        with self._lock:
            if self._loaded_voice is None or self._loaded_name != target_voice:
                self.load(target_voice, allow_download=allow_download)
            loaded = self._loaded_voice

        clamped_speed = max(0.6, min(1.6, float(speed)))
        length_scale = 1.0 / clamped_speed
        syn_config = self._build_synthesis_config(length_scale)

        pcm_parts: list[bytes] = []
        sample_rate = 22050
        sample_channels = 1

        try:
            chunks = (
                loaded.synthesize(clean, syn_config=syn_config)
                if syn_config is not None
                else loaded.synthesize(clean)
            )
            for chunk in chunks:
                if cancel_event is not None and cancel_event.is_set():
                    return AudioSynthesisResult(
                        pcm_int16=b"",
                        sample_rate=sample_rate,
                        channels=sample_channels,
                    )
                sample_rate = int(getattr(chunk, "sample_rate", sample_rate))
                sample_channels = int(getattr(chunk, "sample_channels", sample_channels))
                pcm_parts.append(self._extract_int16_bytes(chunk))
        except Exception as exc:  # noqa: BLE001
            raise SynthesisError(f"Piper synthesis failed: {exc}") from exc

        return AudioSynthesisResult(
            pcm_int16=b"".join(pcm_parts),
            sample_rate=sample_rate,
            channels=sample_channels,
        )

    @staticmethod
    def _build_synthesis_config(length_scale: float) -> Any | None:
        try:
            from piper_tts import SynthesisConfig

            return SynthesisConfig(length_scale=length_scale)
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _extract_int16_bytes(chunk: Any) -> bytes:
        raw = getattr(chunk, "audio_int16_bytes", None)
        if isinstance(raw, (bytes, bytearray)):
            return bytes(raw)
        float_arr = getattr(chunk, "audio_float_array", None)
        if float_arr is not None:
            arr = np.asarray(float_arr, dtype=np.float32)
            return np.clip(np.round(arr * 32767.0), -32768, 32767).astype(np.int16).tobytes()
        return b""
