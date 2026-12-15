"""Customization dialog for the NEXA virtual companion and local voice."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import Qt, Signal, Slot
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from nexa.ui.companion.settings import (
    MAX_CHARACTER_SIZE,
    MIN_CHARACTER_SIZE,
    CompanionSettings,
)
from nexa.voice.base import AudioDeviceInfo
from nexa.voice.models import SUPPORTED_PIPER_VOICES
from nexa.voice.stt_faster_whisper import SUPPORTED_STT_MODELS
from nexa.voice.tts_piper import DEFAULT_PIPER_VOICES


class CompanionSettingsDialog(QDialog):
    """Modal settings dialog for mascot appearance, tray behavior, and voice."""

    settings_applied = Signal(object)

    def __init__(
        self,
        current: CompanionSettings,
        *,
        input_devices: Sequence[AudioDeviceInfo] = (),
        tts_voices: Sequence[str] = DEFAULT_PIPER_VOICES,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._current = current
        self._input_devices = list(input_devices)
        approved_voices = [v for v in tts_voices if v in SUPPORTED_PIPER_VOICES]
        self._tts_voices = approved_voices or list(DEFAULT_PIPER_VOICES)
        self.setObjectName("CompanionSettingsDialog")
        self.setWindowTitle("NEXA Companion & Voice Settings")
        self.setFixedWidth(420)
        self._build_ui(current)

    def _build_ui(self, current: CompanionSettings) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 18, 18, 16)
        layout.setSpacing(10)

        title = QLabel("Companion Appearance & Behavior", self)
        title.setObjectName("ChatTitleLabel")
        layout.addWidget(title)

        size_row = QHBoxLayout()
        size_label = QLabel("Character Size:", self)
        self.size_value_label = QLabel(f"{current.character_size} px", self)
        size_row.addWidget(size_label)
        size_row.addStretch(1)
        size_row.addWidget(self.size_value_label)
        layout.addLayout(size_row)

        self.size_slider = QSlider(Qt.Orientation.Horizontal, self)
        self.size_slider.setRange(MIN_CHARACTER_SIZE, MAX_CHARACTER_SIZE)
        self.size_slider.setSingleStep(4)
        self.size_slider.setValue(current.character_size)
        self.size_slider.valueChanged.connect(self._on_size_changed)
        layout.addWidget(self.size_slider)

        self.animations_checkbox = QCheckBox("Enable smooth mascot animations", self)
        self.animations_checkbox.setChecked(current.animations_enabled)
        layout.addWidget(self.animations_checkbox)

        self.always_on_top_checkbox = QCheckBox("Keep companion always on top", self)
        self.always_on_top_checkbox.setChecked(current.always_on_top)
        layout.addWidget(self.always_on_top_checkbox)

        self.minimize_to_tray_checkbox = QCheckBox(
            "Minimize to system tray when closing main window",
            self,
        )
        self.minimize_to_tray_checkbox.setChecked(current.minimize_to_tray)
        layout.addWidget(self.minimize_to_tray_checkbox)

        layout.addSpacing(6)
        voice_title = QLabel("Local Voice & Speech Settings", self)
        voice_title.setObjectName("ChatTitleLabel")
        layout.addWidget(voice_title)

        self.voice_response_checkbox = QCheckBox(
            "Speak AI responses aloud (Local Piper TTS)",
            self,
        )
        self.voice_response_checkbox.setChecked(current.voice_response_enabled)
        layout.addWidget(self.voice_response_checkbox)

        mic_row = QHBoxLayout()
        mic_row.addWidget(QLabel("Microphone:", self))
        self.mic_combo = QComboBox(self)
        self.mic_combo.addItem("System Default Microphone", None)
        for dev in self._input_devices:
            self.mic_combo.addItem(f"{dev.name} (#{dev.index})", dev.index)
        idx = self.mic_combo.findData(current.input_device_index)
        self.mic_combo.setCurrentIndex(max(0, idx))
        mic_row.addWidget(self.mic_combo, stretch=1)
        layout.addLayout(mic_row)

        stt_row = QHBoxLayout()
        stt_row.addWidget(QLabel("STT Model (CPU):", self))
        self.stt_combo = QComboBox(self)
        for model in SUPPORTED_STT_MODELS:
            self.stt_combo.addItem(model, model)
        stt_idx = self.stt_combo.findData(current.stt_model)
        self.stt_combo.setCurrentIndex(max(0, stt_idx))
        stt_row.addWidget(self.stt_combo, stretch=1)
        layout.addLayout(stt_row)

        tts_row = QHBoxLayout()
        tts_row.addWidget(QLabel("TTS Voice:", self))
        self.tts_combo = QComboBox(self)
        for voice in self._tts_voices:
            self.tts_combo.addItem(voice, voice)
        tts_idx = self.tts_combo.findData(current.tts_voice)
        if tts_idx < 0:
            self.tts_combo.addItem(current.tts_voice, current.tts_voice)
            tts_idx = self.tts_combo.count() - 1
        self.tts_combo.setCurrentIndex(max(0, tts_idx))
        tts_row.addWidget(self.tts_combo, stretch=1)
        layout.addLayout(tts_row)

        speed_row = QHBoxLayout()
        speed_row.addWidget(QLabel("Speech Speed:", self))
        self.speed_value_label = QLabel(f"{current.speech_speed:.2f}x", self)
        speed_row.addStretch(1)
        speed_row.addWidget(self.speed_value_label)
        layout.addLayout(speed_row)

        self.speed_slider = QSlider(Qt.Orientation.Horizontal, self)
        self.speed_slider.setRange(60, 160)
        self.speed_slider.setSingleStep(5)
        self.speed_slider.setValue(int(round(current.speech_speed * 100)))
        self.speed_slider.valueChanged.connect(self._on_speed_changed)
        layout.addWidget(self.speed_slider)

        startup_note = QLabel(
            "Start with Windows: Disabled by default. Microphone activates only on click.",
            self,
        )
        startup_note.setObjectName("BrandSubtitle")
        startup_note.setWordWrap(True)
        layout.addWidget(startup_note)

        button_row = QHBoxLayout()
        button_row.addStretch(1)
        cancel_btn = QPushButton("Cancel", self)
        cancel_btn.clicked.connect(self.reject)
        self.save_button = QPushButton("Save", self)
        self.save_button.setObjectName("PrimaryButton")
        self.save_button.clicked.connect(self._on_save)
        button_row.addWidget(cancel_btn)
        button_row.addWidget(self.save_button)
        layout.addLayout(button_row)

    @Slot(int)
    def _on_size_changed(self, value: int) -> None:
        self.size_value_label.setText(f"{value} px")

    @Slot(int)
    def _on_speed_changed(self, value: int) -> None:
        self.speed_value_label.setText(f"{value / 100.0:.2f}x")

    def build_updated_settings(self) -> CompanionSettings:
        """Build a CompanionSettings object from the current widget values."""
        return CompanionSettings(
            character_size=self.size_slider.value(),
            animations_enabled=self.animations_checkbox.isChecked(),
            always_on_top=self.always_on_top_checkbox.isChecked(),
            minimize_to_tray=self.minimize_to_tray_checkbox.isChecked(),
            companion_visible=self._current.companion_visible,
            position_x=self._current.position_x,
            position_y=self._current.position_y,
            voice_response_enabled=self.voice_response_checkbox.isChecked(),
            stt_model=str(self.stt_combo.currentData() or "tiny.en"),
            tts_voice=str(self.tts_combo.currentData() or "en_US-lessac-medium"),
            speech_speed=self.speed_slider.value() / 100.0,
            input_device_index=self.mic_combo.currentData(),
        )

    @Slot()
    def _on_save(self) -> None:
        updated = self.build_updated_settings()
        self.settings_applied.emit(updated)
        self.accept()
