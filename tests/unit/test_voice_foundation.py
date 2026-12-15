"""Stage 1 unit tests for NEXA voice config, exceptions, permissions, and model paths."""

from __future__ import annotations

from pathlib import Path

import pytest

from nexa.core.config import AppConfig, VoiceConfig
from nexa.core.exceptions import (
    MicrophoneUnavailableError,
    NexaError,
    PermissionDeniedError,
    SynthesisError,
    TranscriptionError,
    ValidationError,
    VoiceError,
)
from nexa.security.permissions import CapabilityTier, PermissionGate
from nexa.voice.models import ensure_voice_model_dirs, resolve_model_path


def test_voice_exceptions_inherit_from_nexa_error() -> None:
    assert issubclass(VoiceError, NexaError)
    assert issubclass(MicrophoneUnavailableError, VoiceError)
    assert issubclass(TranscriptionError, VoiceError)
    assert issubclass(SynthesisError, VoiceError)


def test_voice_config_defaults_and_clamping(tmp_path: Path) -> None:
    cfg = AppConfig(data_dir=tmp_path)
    assert cfg.voice.stt_engine == "faster_whisper"
    assert cfg.voice.stt_model == "tiny.en"
    assert cfg.voice.stt_compute_type == "int8"
    assert cfg.voice.stt_device == "cpu"
    assert cfg.voice.language == "en"
    assert cfg.voice.tts_engine == "piper"
    assert cfg.voice.tts_voice == "en_US-lessac-medium"
    assert cfg.voice.max_record_seconds == 60
    assert cfg.voice.models_dir == (tmp_path / "models").resolve()

    clamped = VoiceConfig(models_dir=tmp_path, speech_speed=4.0, max_record_seconds=300)
    assert clamped.speech_speed == 1.6
    assert clamped.max_record_seconds == 60


def test_permission_gate_requires_explicit_action_for_voice_input() -> None:
    gate = PermissionGate()
    with pytest.raises(PermissionDeniedError):
        gate.check("start_microphone", CapabilityTier.VOICE_INPUT, explicit_user_action=False)

    gate.check("start_microphone", CapabilityTier.VOICE_INPUT, explicit_user_action=True)


def test_safe_voice_model_directory_resolution(tmp_path: Path) -> None:
    models_root = tmp_path / "models"
    stt_dir, tts_dir = ensure_voice_model_dirs(models_root)
    assert stt_dir.is_dir()
    assert tts_dir.is_dir()

    valid = resolve_model_path(models_root, "tts", "en_US-lessac-medium.onnx")
    assert valid.is_relative_to(models_root.resolve())

    with pytest.raises(ValidationError):
        resolve_model_path(models_root, "..", "outside.onnx")


def test_voice_allowlists_reject_tampered_ini_and_prevent_unexpected_downloads(
    tmp_path: Path,
) -> None:
    from nexa.ui.companion.settings import CompanionSettings, CompanionSettingsStore
    from nexa.voice.stt_faster_whisper import FasterWhisperSTT
    from nexa.voice.tts_piper import PiperTTS

    models_root = tmp_path / "models"
    with pytest.raises(ValidationError):
        VoiceConfig(models_dir=models_root, stt_model="../../evil")
    with pytest.raises(ValidationError):
        VoiceConfig(models_dir=models_root, tts_voice="untrusted_voice")

    stt_calls: list[str] = []
    tts_downloads: list[str] = []

    with pytest.raises(ValidationError):
        FasterWhisperSTT(
            models_root,
            model_name="evil/../../repo",
            model_factory=lambda name, **_kw: stt_calls.append(name),
        )
    stt = FasterWhisperSTT(
        models_root,
        model_name="tiny.en",
        model_factory=lambda name, **_kw: stt_calls.append(name),
    )
    with pytest.raises(ValidationError):
        stt.set_model_name("large-v3-unapproved")
    assert stt_calls == []

    with pytest.raises(ValidationError):
        PiperTTS(
            models_root,
            default_voice="../escape",
            voice_downloader=lambda voice, _d: tts_downloads.append(voice) or "",
        )
    tts = PiperTTS(
        models_root,
        default_voice="en_US-lessac-medium",
        voice_downloader=lambda voice, _d: tts_downloads.append(voice) or "",
    )
    with pytest.raises(ValidationError):
        tts.set_voice("custom_unapproved_voice")
    with pytest.raises(ValidationError):
        tts.synthesize("Hello", voice="../../evil")
    assert tts_downloads == []

    with pytest.raises(ValidationError):
        CompanionSettings(stt_model="bad-model", tts_voice="en_US-lessac-medium")

    ini_path = tmp_path / "companion.ini"
    ini_path.write_text(
        "[voice]\nstt_model=../../malicious\ntts_voice=arbitrary_remote_voice\n",
        encoding="utf-8",
    )
    loaded = CompanionSettingsStore(ini_path).load()
    assert loaded.stt_model == "tiny.en"
    assert loaded.tts_voice == "en_US-lessac-medium"
