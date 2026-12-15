"""Safe local voice model directory management without traversal risks."""

from __future__ import annotations

from pathlib import Path

from nexa.core.exceptions import ValidationError
from nexa.security.validators import validate_safe_path

SUPPORTED_STT_MODELS: tuple[str, ...] = ("tiny.en", "base.en", "tiny", "base", "small")
DEFAULT_PIPER_VOICES: tuple[str, ...] = (
    "en_US-lessac-medium",
    "en_US-amy-low",
    "en_GB-alan-medium",
)
SUPPORTED_PIPER_VOICES: frozenset[str] = frozenset(DEFAULT_PIPER_VOICES)


def validate_stt_model_name(model_name: object) -> str:
    """Validate STT model identifier strictly against SUPPORTED_STT_MODELS."""
    if not isinstance(model_name, str):
        raise ValidationError("STT model name must be a string.")
    cleaned = model_name.strip()
    if (
        not cleaned
        or "\x00" in cleaned
        or ".." in cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or cleaned not in SUPPORTED_STT_MODELS
    ):
        raise ValidationError(
            f"Unsupported STT model '{model_name}'. Allowed: {', '.join(SUPPORTED_STT_MODELS)}."
        )
    return cleaned


def validate_tts_voice_name(voice_name: object) -> str:
    """Validate Piper TTS voice identifier strictly against SUPPORTED_PIPER_VOICES."""
    if not isinstance(voice_name, str):
        raise ValidationError("TTS voice name must be a string.")
    cleaned = voice_name.strip()
    if (
        not cleaned
        or "\x00" in cleaned
        or ".." in cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or cleaned not in SUPPORTED_PIPER_VOICES
    ):
        allowed = ", ".join(DEFAULT_PIPER_VOICES)
        raise ValidationError(f"Unsupported TTS voice '{voice_name}'. Allowed: {allowed}.")
    return cleaned


def ensure_voice_model_dirs(models_root: Path) -> tuple[Path, Path]:
    """Create and return local `(stt_dir, tts_dir)` folders under `models_root`."""
    resolved_root = models_root.expanduser().resolve()
    stt_dir = validate_safe_path(resolved_root / "stt", resolved_root)
    tts_dir = validate_safe_path(resolved_root / "tts", resolved_root)
    stt_dir.mkdir(parents=True, exist_ok=True)
    tts_dir.mkdir(parents=True, exist_ok=True)
    return stt_dir, tts_dir


def resolve_model_path(models_root: Path, *parts: str) -> Path:
    """Resolve a subpath inside `models_root`, rejecting path traversal."""
    if not parts:
        raise ValidationError("Model subpath cannot be empty.")
    resolved_root = models_root.expanduser().resolve()
    candidate = resolved_root.joinpath(*parts)
    return validate_safe_path(candidate, resolved_root)
