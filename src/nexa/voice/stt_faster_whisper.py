"""Offline Speech-to-Text adapter powered by Faster-Whisper (CPU int8)."""

from __future__ import annotations

import gc
import logging
import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from nexa.core.exceptions import TranscriptionError
from nexa.voice.base import RecordedAudio
from nexa.voice.models import (
    SUPPORTED_STT_MODELS as SUPPORTED_STT_MODELS,
)
from nexa.voice.models import (
    ensure_voice_model_dirs,
    validate_stt_model_name,
)

logger = logging.getLogger(__name__)


class FasterWhisperSTT:
    """Lazy-loading CPU int8 Faster-Whisper STT engine."""

    def __init__(
        self,
        models_root: Path,
        *,
        model_name: str = "tiny.en",
        device: str = "cpu",
        compute_type: str = "int8",
        cpu_threads: int = 4,
        model_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._models_root = models_root
        self._model_name = validate_stt_model_name(model_name)
        self._device = device
        self._compute_type = compute_type
        self._cpu_threads = max(1, cpu_threads)
        self._model_factory = model_factory
        self._lock = threading.RLock()
        self._model: Any | None = None

    @property
    def engine_name(self) -> str:
        """Return unique STT engine identifier."""
        return "faster_whisper"

    @property
    def model_name(self) -> str:
        """Return configured Whisper model name."""
        return self._model_name

    @property
    def is_loaded(self) -> bool:
        """Return True when the Whisper model is currently loaded in RAM."""
        with self._lock:
            return self._model is not None

    def set_model_name(self, model_name: str) -> None:
        """Validate and switch target STT model, unloading previously loaded weights."""
        clean = validate_stt_model_name(model_name)
        if clean == self._model_name:
            return
        with self._lock:
            self._model_name = clean
            self.unload()

    def load(self) -> None:
        """Lazily load Faster-Whisper onto CPU with int8 quantization."""
        with self._lock:
            if self._model is not None:
                return
            self._model_name = validate_stt_model_name(self._model_name)
            stt_dir, _ = ensure_voice_model_dirs(self._models_root)
            os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
            factory = self._model_factory
            if factory is None:
                try:
                    from faster_whisper import WhisperModel

                    factory = WhisperModel
                except Exception as exc:  # noqa: BLE001
                    raise TranscriptionError(
                        f"Faster-Whisper could not be imported: {exc}"
                    ) from exc

            try:
                logger.info(
                    "Loading Faster-Whisper model '%s' (%s, %s)...",
                    self._model_name,
                    self._device,
                    self._compute_type,
                )
                self._model = factory(
                    self._model_name,
                    device=self._device,
                    compute_type=self._compute_type,
                    cpu_threads=self._cpu_threads,
                    download_root=str(stt_dir),
                )
                logger.info("Faster-Whisper model '%s' ready.", self._model_name)
            except MemoryError as exc:
                self._model = None
                raise TranscriptionError(
                    f"Not enough RAM to load STT model '{self._model_name}'. "
                    "Try closing heavy apps or switching to 'tiny.en'."
                ) from exc
            except Exception as exc:  # noqa: BLE001
                self._model = None
                raise TranscriptionError(
                    f"Could not load STT model '{self._model_name}': {exc}"
                ) from exc

    def unload(self) -> None:
        """Unload model weights from memory to free RAM."""
        with self._lock:
            if self._model is not None:
                self._model = None
                gc.collect()
                logger.info("Unloaded Faster-Whisper model '%s' from RAM.", self._model_name)

    def transcribe(
        self,
        audio: RecordedAudio,
        *,
        language: str = "en",
        cancel_event: threading.Event | None = None,
    ) -> str:
        """Transcribe an in-memory 16kHz Int16 recording into text."""
        if len(audio.pcm_int16) < 2:
            return ""
        if cancel_event is not None and cancel_event.is_set():
            return ""

        with self._lock:
            if self._model is None:
                self.load()
            model = self._model

        usable_len = len(audio.pcm_int16) - (len(audio.pcm_int16) % 2)
        samples = (
            np.frombuffer(audio.pcm_int16[:usable_len], dtype=np.int16).astype(np.float32) / 32768.0
        )
        if samples.size == 0:
            return ""

        lang_arg: str | None = None if self._model_name.endswith(".en") else language
        try:
            segments, _info = model.transcribe(
                samples,
                language=lang_arg,
                beam_size=1,
                vad_filter=True,
                condition_on_previous_text=False,
            )
            parts: list[str] = []
            for segment in segments:
                if cancel_event is not None and cancel_event.is_set():
                    return ""
                text = str(getattr(segment, "text", "")).strip()
                if text:
                    parts.append(text)
            return " ".join(parts).strip()
        except Exception as exc:  # noqa: BLE001
            raise TranscriptionError(f"Speech recognition failed: {exc}") from exc
