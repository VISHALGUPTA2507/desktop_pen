"""Typed protocols and data models for NEXA's local voice subsystem."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class AudioDeviceInfo:
    """Metadata describing a local audio input device."""

    index: int
    name: str
    max_input_channels: int
    default_sample_rate: int


@dataclass(frozen=True, slots=True)
class RecordedAudio:
    """In-memory captured microphone audio (never persisted by default)."""

    pcm_int16: bytes
    sample_rate: int
    channels: int
    duration_seconds: float
    peak_rms: float
    mean_rms: float


@dataclass(frozen=True, slots=True)
class AudioSynthesisResult:
    """Synthesized mono PCM speech buffer ready for local playback."""

    pcm_int16: bytes
    sample_rate: int
    channels: int = 1


@runtime_checkable
class AudioCapture(Protocol):
    """Protocol for explicit user-triggered microphone capture."""

    def list_input_devices(self) -> list[AudioDeviceInfo]:
        """Enumerate available microphone input devices."""
        ...

    def start(
        self,
        *,
        device_index: int | None = None,
        sample_rate: int = 16000,
        on_level: Callable[[float], None] | None = None,
    ) -> None:
        """Open and start microphone capture."""
        ...

    def stop(self) -> RecordedAudio:
        """Stop recording and return the captured in-memory PCM buffer."""
        ...

    def cancel(self) -> None:
        """Stop recording immediately and discard buffered audio."""
        ...

    def close(self) -> None:
        """Release underlying audio resources."""
        ...


@runtime_checkable
class AudioPlayer(Protocol):
    """Protocol for non-blocking local PCM speech playback."""

    def play_pcm(
        self,
        audio: AudioSynthesisResult,
        cancel_event: threading.Event | None = None,
    ) -> None:
        """Play synthesized PCM audio until completion or cancellation."""
        ...

    def stop(self) -> None:
        """Stop active playback immediately."""
        ...

    def close(self) -> None:
        """Release underlying playback resources."""
        ...


@runtime_checkable
class STTEngine(Protocol):
    """Protocol for offline Speech-to-Text engines."""

    @property
    def engine_name(self) -> str:
        """Return unique STT engine name."""
        ...

    @property
    def is_loaded(self) -> bool:
        """Return whether model weights are currently held in memory."""
        ...

    def load(self) -> None:
        """Load local STT model into CPU RAM."""
        ...

    def unload(self) -> None:
        """Unload STT model to reclaim RAM."""
        ...

    def transcribe(
        self,
        audio: RecordedAudio,
        *,
        language: str = "en",
        cancel_event: threading.Event | None = None,
    ) -> str:
        """Transcribe in-memory PCM audio into text."""
        ...


@runtime_checkable
class TTSEngine(Protocol):
    """Protocol for offline Text-to-Speech engines."""

    @property
    def engine_name(self) -> str:
        """Return unique TTS engine name."""
        ...

    @property
    def is_loaded(self) -> bool:
        """Return whether voice model is currently held in memory."""
        ...

    def load(self) -> None:
        """Load local TTS voice model into CPU RAM."""
        ...

    def unload(self) -> None:
        """Unload TTS voice model to reclaim RAM."""
        ...

    def list_voices(self) -> list[str]:
        """Return locally installed voice identifiers."""
        ...

    def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float = 1.0,
        cancel_event: threading.Event | None = None,
    ) -> AudioSynthesisResult:
        """Synthesize text into a mono Int16 PCM buffer."""
        ...
