"""Typed application configuration for NEXA."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from nexa.core.exceptions import ValidationError
from nexa.security.validators import validate_local_endpoint
from nexa.voice.models import validate_stt_model_name, validate_tts_voice_name


def default_data_dir() -> Path:
    """Return the default Windows/local user data directory for NEXA."""
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "NEXA"
    return Path.home() / ".nexa"


def default_approved_roots() -> tuple[Path, ...]:
    """Return default user-space directories approved for bounded file automation."""
    home = Path.home()
    return tuple(
        (home / name).resolve() for name in ("Desktop", "Documents", "Downloads", "Pictures")
    )


@dataclass(frozen=True, slots=True)
class AppAllowlistEntry:
    """Configurable safe desktop application definition."""

    key: str
    display_name: str
    aliases: tuple[str, ...]
    executable: str
    args: tuple[str, ...] = ()


def default_allowed_apps() -> dict[str, AppAllowlistEntry]:
    """Return default allowlisted Windows applications with configurable executables."""
    entries = (
        AppAllowlistEntry(
            key="chrome",
            display_name="Google Chrome",
            aliases=("chrome", "google chrome", "browser"),
            executable="chrome.exe",
        ),
        AppAllowlistEntry(
            key="vscode",
            display_name="Visual Studio Code",
            aliases=("vscode", "vs code", "visual studio code", "code"),
            executable="code.cmd",
        ),
        AppAllowlistEntry(
            key="notepad",
            display_name="Notepad",
            aliases=("notepad",),
            executable="notepad.exe",
        ),
        AppAllowlistEntry(
            key="calculator",
            display_name="Calculator",
            aliases=("calculator", "calc"),
            executable="calc.exe",
        ),
        AppAllowlistEntry(
            key="explorer",
            display_name="File Explorer",
            aliases=("explorer", "file explorer", "files"),
            executable="explorer.exe",
        ),
    )
    return {entry.key: entry for entry in entries}


@dataclass(frozen=True, slots=True)
class AIConfig:
    """Configuration for the local AI provider."""

    provider_name: str = "ollama"
    base_url: str = "http://127.0.0.1:11434"
    model: str = "qwen2.5:1.5b"
    num_ctx: int = 2048
    temperature: float = 0.4
    timeout_seconds: float = 60.0
    max_history_messages: int = 12
    max_context_chars: int = 6000

    def __post_init__(self) -> None:
        normalized = validate_local_endpoint(self.base_url)
        object.__setattr__(self, "base_url", normalized)


@dataclass(frozen=True, slots=True)
class StorageConfig:
    """Configuration for local SQLite storage."""

    db_path: Path
    conversation_page_limit: int = 50
    message_page_limit: int = 100


@dataclass(frozen=True, slots=True)
class LogConfig:
    """Configuration for application logging."""

    log_dir: Path
    level: str = "INFO"
    max_bytes: int = 2 * 1024 * 1024
    backup_count: int = 3


@dataclass(frozen=True, slots=True)
class VoiceConfig:
    """Configuration for local CPU-first STT, TTS, and microphone capture."""

    models_dir: Path
    stt_engine: str = "faster_whisper"
    stt_model: str = "tiny.en"
    stt_compute_type: str = "int8"
    stt_device: str = "cpu"
    language: str = "en"
    tts_engine: str = "piper"
    tts_voice: str = "en_US-lessac-medium"
    speech_speed: float = 1.0
    voice_response_enabled: bool = True
    input_device_index: int | None = None
    sample_rate: int = 16000
    max_record_seconds: int = 60
    silence_rms_threshold: float = 0.012
    idle_unload_seconds: int = 300

    def __post_init__(self) -> None:
        clean_stt = validate_stt_model_name(self.stt_model)
        clean_tts = validate_tts_voice_name(self.tts_voice)
        clamped_speed = max(0.6, min(1.6, float(self.speech_speed)))
        clamped_seconds = max(5, min(60, int(self.max_record_seconds)))
        object.__setattr__(self, "stt_model", clean_stt)
        object.__setattr__(self, "tts_voice", clean_tts)
        object.__setattr__(self, "speech_speed", clamped_speed)
        object.__setattr__(self, "max_record_seconds", clamped_seconds)
        object.__setattr__(self, "models_dir", self.models_dir.expanduser().resolve())


@dataclass(frozen=True, slots=True)
class AutomationConfig:
    """Configuration for Phase 4 safe local Windows automation."""

    screenshots_dir: Path
    approved_roots: tuple[Path, ...] = field(default_factory=default_approved_roots)
    allowed_apps: dict[str, AppAllowlistEntry] = field(default_factory=default_allowed_apps)
    action_timeout_seconds: float = 20.0
    max_search_results: int = 50
    max_document_chars: int = 8000
    allowed_input_apps: tuple[str, ...] = ("notepad",)
    max_input_chars: int = 1000
    allow_shell_execution: bool = False
    allow_recycle_bin_delete: bool = False

    def __post_init__(self) -> None:
        resolved_roots = tuple(p.expanduser().resolve() for p in self.approved_roots)
        object.__setattr__(self, "approved_roots", resolved_roots)
        object.__setattr__(self, "screenshots_dir", self.screenshots_dir.expanduser().resolve())
        normalized_input_apps: list[str] = []
        for raw_key in self.allowed_input_apps:
            key = str(raw_key).strip().lower()
            if not key or key not in self.allowed_apps:
                raise ValidationError(
                    f"Input target '{raw_key}' must belong to configured allowed_apps."
                )
            if key not in normalized_input_apps:
                normalized_input_apps.append(key)
        if not normalized_input_apps:
            raise ValidationError("AutomationConfig.allowed_input_apps cannot be empty.")
        object.__setattr__(self, "allowed_input_apps", tuple(normalized_input_apps))
        if isinstance(self.max_input_chars, bool) or not isinstance(self.max_input_chars, int):
            raise ValidationError("AutomationConfig.max_input_chars must be an integer.")
        object.__setattr__(self, "max_input_chars", max(1, min(4000, int(self.max_input_chars))))
        # Arbitrary shell execution is permanently disabled.
        object.__setattr__(self, "allow_shell_execution", False)


@dataclass(frozen=True, slots=True)
class AppConfig:
    """Top-level NEXA configuration."""

    app_name: str = "NEXA"
    data_dir: Path = field(default_factory=default_data_dir)
    ai: AIConfig = field(default_factory=AIConfig)
    storage: StorageConfig = field(init=False)
    logging: LogConfig = field(init=False)
    voice: VoiceConfig = field(init=False)
    automation: AutomationConfig = field(init=False)

    def __post_init__(self) -> None:
        resolved_data = self.data_dir.expanduser().resolve()
        object.__setattr__(self, "data_dir", resolved_data)
        object.__setattr__(
            self,
            "storage",
            StorageConfig(db_path=resolved_data / "nexa.db"),
        )
        object.__setattr__(
            self,
            "logging",
            LogConfig(
                log_dir=resolved_data / "logs",
                level=os.environ.get("NEXA_LOG_LEVEL", "INFO").upper(),
            ),
        )
        object.__setattr__(
            self,
            "voice",
            VoiceConfig(models_dir=resolved_data / "models"),
        )
        object.__setattr__(
            self,
            "automation",
            AutomationConfig(screenshots_dir=resolved_data / "screenshots"),
        )

    @classmethod
    def from_env(cls) -> AppConfig:
        """Build configuration from environment overrides with safe local defaults."""
        env_dir = os.environ.get("NEXA_DATA_DIR")
        data_dir = Path(env_dir) if env_dir else default_data_dir()
        base_url = os.environ.get("NEXA_OLLAMA_URL", "http://127.0.0.1:11434")
        model = os.environ.get("NEXA_MODEL", "qwen2.5:1.5b")
        ai = AIConfig(base_url=base_url, model=model)
        return cls(data_dir=data_dir, ai=ai)
