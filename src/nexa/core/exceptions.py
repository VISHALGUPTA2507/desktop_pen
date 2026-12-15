"""Domain exceptions for NEXA."""

from __future__ import annotations


class NexaError(Exception):
    """Base exception for all NEXA domain errors."""


class ProviderError(NexaError):
    """Base exception for AI provider failures."""


class ProviderUnavailableError(ProviderError):
    """Raised when the local AI runtime cannot be reached."""


class ModelNotFoundError(ProviderError):
    """Raised when the requested local model is not available."""


class ProviderResponseError(ProviderError):
    """Raised when the AI provider returns an invalid or error payload."""


class StorageError(NexaError):
    """Raised when a local database operation fails."""


class ValidationError(NexaError):
    """Raised when input, URL, or path validation fails."""


class PermissionDeniedError(NexaError):
    """Raised when an action violates the NEXA permission policy."""


class VoiceError(NexaError):
    """Base exception for local voice capture, STT, TTS, and playback errors."""


class MicrophoneUnavailableError(VoiceError):
    """Raised when no working microphone is available or capture fails."""


class TranscriptionError(VoiceError):
    """Raised when local Speech-to-Text fails or cannot load its model."""


class SynthesisError(VoiceError):
    """Raised when local Text-to-Speech synthesis or playback fails."""


class AutomationError(NexaError):
    """Base exception for local Windows automation errors."""


class ActionValidationError(AutomationError):
    """Raised when an automation action request fails schema or policy validation."""


class ActionTimeoutError(AutomationError):
    """Raised when an automation action exceeds its execution timeout."""
