"""Fallback Windows SAPI5 TTS engine via pyttsx3 (lazy, optional dependency)."""

from __future__ import annotations

import logging
import tempfile
import threading
import wave
from pathlib import Path
from typing import Any

from nexa.core.exceptions import SynthesisError
from nexa.voice.base import AudioSynthesisResult

logger = logging.getLogger(__name__)


class SapiTTS:
    """Fallback TTSEngine wrapping pyttsx3/Windows SAPI5 when Piper is unavailable."""

    def __init__(self, *, pyttsx3_module: Any | None = None) -> None:
        self._pyttsx3 = pyttsx3_module
        self._lock = threading.RLock()
        self._loaded = False

    @property
    def engine_name(self) -> str:
        """Return unique TTS engine identifier."""
        return "sapi5"

    @property
    def is_loaded(self) -> bool:
        """Return True once SAPI5 availability has been verified."""
        with self._lock:
            return self._loaded

    def _get_module(self) -> Any:
        if self._pyttsx3 is not None:
            return self._pyttsx3
        try:
            import pyttsx3

            self._pyttsx3 = pyttsx3
            return pyttsx3
        except Exception as exc:  # noqa: BLE001
            raise SynthesisError(
                "Windows SAPI5 fallback requires 'pyttsx3' (not installed)."
            ) from exc

    def load(self) -> None:
        """Verify pyttsx3 availability without keeping persistent COM objects."""
        self._get_module()
        with self._lock:
            self._loaded = True

    def unload(self) -> None:
        """Mark fallback engine unloaded."""
        with self._lock:
            self._loaded = False

    def list_voices(self) -> list[str]:
        """List installed Windows SAPI5 voice names."""
        mod = self._get_module()
        try:
            engine = mod.init()
            voices = engine.getProperty("voices") or []
            return [str(getattr(v, "name", getattr(v, "id", "SAPI5"))) for v in voices]
        except Exception as exc:  # noqa: BLE001
            raise SynthesisError(f"Could not enumerate Windows SAPI5 voices: {exc}") from exc

    def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float = 1.0,
        cancel_event: threading.Event | None = None,
    ) -> AudioSynthesisResult:
        """Render text to a temporary in-memory PCM buffer via SAPI5 save_to_file."""
        clean = text.strip()
        if not clean or (cancel_event is not None and cancel_event.is_set()):
            return AudioSynthesisResult(pcm_int16=b"", sample_rate=22050, channels=1)

        mod = self._get_module()
        with tempfile.TemporaryDirectory(prefix="nexa_sapi_") as tmp_dir:
            wav_path = Path(tmp_dir) / "speech.wav"
            try:
                engine = mod.init()
                base_rate = int(engine.getProperty("rate") or 180)
                engine.setProperty("rate", int(base_rate * max(0.6, min(1.6, speed))))
                if voice:
                    for v in engine.getProperty("voices") or []:
                        if voice.lower() in str(getattr(v, "name", "")).lower():
                            engine.setProperty("voice", v.id)
                            break
                engine.save_to_file(clean, str(wav_path))
                engine.runAndWait()
                if not wav_path.exists():
                    raise SynthesisError("SAPI5 did not produce output audio.")
                with wave.open(str(wav_path), "rb") as wf:
                    return AudioSynthesisResult(
                        pcm_int16=wf.readframes(wf.getnframes()),
                        sample_rate=wf.getframerate(),
                        channels=wf.getnchannels(),
                    )
            except SynthesisError:
                raise
            except Exception as exc:  # noqa: BLE001
                raise SynthesisError(f"SAPI5 speech synthesis failed: {exc}") from exc
