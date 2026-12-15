"""Persistent companion and voice preferences with screen clamping."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QPoint, QRect, QSettings
from PySide6.QtGui import QGuiApplication

from nexa.core.exceptions import ValidationError
from nexa.security.validators import validate_ollama_model_name
from nexa.voice.models import validate_stt_model_name, validate_tts_voice_name

logger = logging.getLogger(__name__)

MIN_CHARACTER_SIZE = 72
MAX_CHARACTER_SIZE = 160
DEFAULT_CHARACTER_SIZE = 96
_SCREEN_MARGIN = 16


@dataclass(frozen=True, slots=True)
class CompanionSettings:
    """User-customizable settings for NEXA companion and local voice."""

    character_size: int = DEFAULT_CHARACTER_SIZE
    animations_enabled: bool = True
    always_on_top: bool = True
    minimize_to_tray: bool = True
    companion_visible: bool = True
    position_x: int | None = None
    position_y: int | None = None
    voice_response_enabled: bool = True
    stt_model: str = "tiny.en"
    tts_voice: str = "en_US-lessac-medium"
    speech_speed: float = 1.0
    input_device_index: int | None = None
    ai_model: str | None = None

    def __post_init__(self) -> None:
        clamped = max(MIN_CHARACTER_SIZE, min(MAX_CHARACTER_SIZE, int(self.character_size)))
        clamped_speed = max(0.6, min(1.6, float(self.speech_speed)))
        clean_stt = validate_stt_model_name(self.stt_model)
        clean_tts = validate_tts_voice_name(self.tts_voice)
        clean_ai_model = (
            validate_ollama_model_name(self.ai_model)
            if self.ai_model is not None and str(self.ai_model).strip()
            else None
        )
        object.__setattr__(self, "character_size", clamped)
        object.__setattr__(self, "speech_speed", clamped_speed)
        object.__setattr__(self, "stt_model", clean_stt)
        object.__setattr__(self, "tts_voice", clean_tts)
        object.__setattr__(self, "ai_model", clean_ai_model)


def clamp_point_to_rect(point: QPoint, width: int, height: int, bounds: QRect) -> QPoint:
    """Clamp a widget's top-left position so it stays completely inside bounds."""
    max_x = max(bounds.left(), bounds.right() - width + 1)
    max_y = max(bounds.top(), bounds.bottom() - height + 1)
    x = max(bounds.left(), min(point.x(), max_x))
    y = max(bounds.top(), min(point.y(), max_y))
    return QPoint(x, y)


def clamp_position_to_screens(
    position_x: int | None,
    position_y: int | None,
    width: int,
    height: int,
) -> QPoint:
    """Restore a saved companion position safely within available screen geometry."""
    screens = QGuiApplication.screens()
    primary = QGuiApplication.primaryScreen()
    if primary is None and not screens:
        return QPoint(position_x or 100, position_y or 100)

    if position_x is None or position_y is None:
        ref_rect = (primary or screens[0]).availableGeometry()
        default_x = ref_rect.right() - width - _SCREEN_MARGIN
        default_y = ref_rect.bottom() - height - _SCREEN_MARGIN
        return clamp_point_to_rect(QPoint(default_x, default_y), width, height, ref_rect)

    candidate = QPoint(position_x, position_y)
    center = QPoint(position_x + width // 2, position_y + height // 2)

    for screen in screens:
        avail = screen.availableGeometry()
        if avail.contains(center):
            return clamp_point_to_rect(candidate, width, height, avail)

    best_rect = (primary or screens[0]).availableGeometry()
    best_dist = float("inf")
    for screen in screens:
        avail = screen.availableGeometry()
        sc = avail.center()
        dist = (sc.x() - center.x()) ** 2 + (sc.y() - center.y()) ** 2
        if dist < best_dist:
            best_dist = dist
            best_rect = avail

    return clamp_point_to_rect(candidate, width, height, best_rect)


class CompanionSettingsStore:
    """INI-backed QSettings store for companion appearance, window, and voice state."""

    def __init__(self, settings_path: Path) -> None:
        self._settings_path = settings_path
        self._settings_path.parent.mkdir(parents=True, exist_ok=True)
        self._store = QSettings(str(self._settings_path), QSettings.Format.IniFormat)

    @property
    def settings_path(self) -> Path:
        """Return the INI file path used for persistence."""
        return self._settings_path

    def load(self) -> CompanionSettings:
        """Load companion and voice settings with safe defaults."""
        raw_stt = self._read_str("voice/stt_model", "tiny.en")
        try:
            safe_stt = validate_stt_model_name(raw_stt)
        except ValidationError:
            logger.warning("Ignoring invalid STT model setting in companion.ini; using default.")
            safe_stt = "tiny.en"

        raw_tts = self._read_str("voice/tts_voice", "en_US-lessac-medium")
        try:
            safe_tts = validate_tts_voice_name(raw_tts)
        except ValidationError:
            logger.warning("Ignoring invalid TTS voice setting in companion.ini; using default.")
            safe_tts = "en_US-lessac-medium"

        raw_ai_model = self._store.value("ai/model", "")
        safe_ai_model: str | None = None
        if raw_ai_model is not None and str(raw_ai_model).strip():
            try:
                safe_ai_model = validate_ollama_model_name(str(raw_ai_model))
            except ValidationError:
                logger.warning("Ignoring invalid AI model setting in companion.ini.")
                safe_ai_model = None

        return CompanionSettings(
            character_size=self._read_int("companion/character_size", DEFAULT_CHARACTER_SIZE),
            animations_enabled=self._read_bool("companion/animations_enabled", True),
            always_on_top=self._read_bool("companion/always_on_top", True),
            minimize_to_tray=self._read_bool("companion/minimize_to_tray", True),
            companion_visible=self._read_bool("companion/visible", True),
            position_x=self._read_optional_int("companion/position_x"),
            position_y=self._read_optional_int("companion/position_y"),
            voice_response_enabled=self._read_bool("voice/response_enabled", True),
            stt_model=safe_stt,
            tts_voice=safe_tts,
            speech_speed=self._read_float("voice/speech_speed", 1.0),
            input_device_index=self._read_optional_int("voice/input_device_index"),
            ai_model=safe_ai_model,
        )

    def save(self, settings: CompanionSettings) -> None:
        """Persist companion and voice settings to disk."""
        self._store.setValue("companion/character_size", settings.character_size)
        self._store.setValue("companion/animations_enabled", settings.animations_enabled)
        self._store.setValue("companion/always_on_top", settings.always_on_top)
        self._store.setValue("companion/minimize_to_tray", settings.minimize_to_tray)
        self._store.setValue("companion/visible", settings.companion_visible)
        if settings.position_x is not None and settings.position_y is not None:
            self._store.setValue("companion/position_x", settings.position_x)
            self._store.setValue("companion/position_y", settings.position_y)

        self._store.setValue("voice/response_enabled", settings.voice_response_enabled)
        self._store.setValue("voice/stt_model", settings.stt_model)
        self._store.setValue("voice/tts_voice", settings.tts_voice)
        self._store.setValue("voice/speech_speed", settings.speech_speed)
        if settings.input_device_index is None:
            self._store.remove("voice/input_device_index")
        else:
            self._store.setValue("voice/input_device_index", settings.input_device_index)
        if settings.ai_model is None:
            self._store.remove("ai/model")
        else:
            self._store.setValue("ai/model", settings.ai_model)
        self._store.sync()

    def _read_int(self, key: str, default: int) -> int:
        raw = self._store.value(key, default)
        try:
            return int(raw)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return default

    def _read_float(self, key: str, default: float) -> float:
        raw = self._store.value(key, default)
        try:
            return float(raw)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return default

    def _read_str(self, key: str, default: str) -> str:
        raw = self._store.value(key, default)
        cleaned = str(raw).strip() if raw is not None else ""
        return cleaned or default

    def _read_optional_int(self, key: str) -> int | None:
        if not self._store.contains(key):
            return None
        raw = self._store.value(key)
        if raw is None or str(raw).strip() == "":
            return None
        try:
            return int(raw)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return None

    def _read_bool(self, key: str, default: bool) -> bool:
        raw = self._store.value(key, default)
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, str):
            return raw.strip().lower() in {"1", "true", "yes", "on"}
        return bool(raw)
