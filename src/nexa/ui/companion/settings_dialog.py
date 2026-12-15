"""Customization dialog for the NEXA virtual companion and local voice."""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, Qt, QThread, Signal, Slot
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from nexa.core.exceptions import NexaError
from nexa.ui.companion.settings import (
    MAX_CHARACTER_SIZE,
    MIN_CHARACTER_SIZE,
    CompanionSettings,
)
from nexa.voice.base import AudioDeviceInfo
from nexa.voice.models import SUPPORTED_PIPER_VOICES
from nexa.voice.stt_faster_whisper import SUPPORTED_STT_MODELS
from nexa.voice.tts_piper import DEFAULT_PIPER_VOICES

if TYPE_CHECKING:
    from nexa.security.owner_auth import OwnerAuthManager
    from nexa.voice.manager import VoiceManager


class ModelListWorker(QObject):
    """Fetches locally installed Ollama models off the Qt GUI thread."""

    loaded = Signal(list)
    failed = Signal(str)
    finished = Signal()

    def __init__(self, model_lister: Callable[[], list[str]]) -> None:
        super().__init__()
        self._model_lister = model_lister

    @Slot()
    def run(self) -> None:
        """Query local Ollama model list cleanly without blocking UI."""
        try:
            models = list(self._model_lister())
            self.loaded.emit(models)
        except NexaError as exc:
            self.failed.emit(str(exc))
        except Exception:  # noqa: BLE001
            self.failed.emit("Unable to reach local Ollama to list installed models.")
        finally:
            self.finished.emit()


class MicTestWorker(QObject):
    """Runs bounded explicit microphone self-test off the Qt GUI thread."""

    level_percent = Signal(int)
    completed = Signal(object)
    failed = Signal(str)
    finished = Signal()

    def __init__(
        self,
        voice_manager: VoiceManager,
        *,
        device_index: int | None,
        duration_seconds: float = 2.0,
        cancel_event: threading.Event | None = None,
    ) -> None:
        super().__init__()
        self._voice_manager = voice_manager
        self._device_index = device_index
        self._duration_seconds = duration_seconds
        self._cancel_event = cancel_event or threading.Event()

    def _handle_level(self, rms: float) -> None:
        percent = min(100, max(0, int((rms / 3000.0) * 100.0)))
        self.level_percent.emit(percent)

    @Slot()
    def run(self) -> None:
        """Capture short in-memory microphone audio cleanly."""
        try:
            result = self._voice_manager.run_microphone_test(
                explicit_user_action=True,
                duration_seconds=self._duration_seconds,
                device_index=self._device_index,
                on_level=self._handle_level,
                cancel_event=self._cancel_event,
            )
            self.completed.emit(result)
        except NexaError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"Microphone test failed: {exc}")
        finally:
            self.finished.emit()


class SpeakerTestWorker(QObject):
    """Runs bounded explicit speaker TTS self-test off the Qt GUI thread."""

    completed = Signal(object)
    failed = Signal(str)
    finished = Signal()

    def __init__(
        self,
        voice_manager: VoiceManager,
        *,
        tts_voice: str | None,
        speech_speed: float,
        cancel_event: threading.Event | None = None,
    ) -> None:
        super().__init__()
        self._voice_manager = voice_manager
        self._tts_voice = tts_voice
        self._speech_speed = speech_speed
        self._cancel_event = cancel_event or threading.Event()

    @Slot()
    def run(self) -> None:
        """Synthesize and initiate speaker playback of a brief local phrase."""
        try:
            result = self._voice_manager.run_speaker_test(
                explicit_user_action=True,
                tts_voice=self._tts_voice,
                speech_speed=self._speech_speed,
                respect_mute=True,
                allow_fallback=False,
                cancel_event=self._cancel_event,
            )
            self.completed.emit(result)
        except NexaError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"Speaker test failed: {exc}")
        finally:
            self.finished.emit()


class CompanionSettingsDialog(QDialog):
    """Modal settings dialog for mascot appearance, tray behavior, and voice."""

    settings_applied = Signal(object)

    def __init__(
        self,
        current: CompanionSettings,
        *,
        input_devices: Sequence[AudioDeviceInfo] = (),
        tts_voices: Sequence[str] = DEFAULT_PIPER_VOICES,
        active_model: str = "qwen2.5:1.5b",
        installed_models: Sequence[str] = (),
        model_lister: Callable[[], list[str]] | None = None,
        is_busy_callback: Callable[[], bool] | None = None,
        voice_manager: VoiceManager | None = None,
        owner_auth: OwnerAuthManager | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._current = current
        self._input_devices = list(input_devices)
        approved_voices = [v for v in tts_voices if v in SUPPORTED_PIPER_VOICES]
        self._tts_voices = approved_voices or list(DEFAULT_PIPER_VOICES)
        self._active_model = active_model
        self._installed_models = list(installed_models)
        self._model_lister = model_lister
        self._is_busy_callback = is_busy_callback
        self._voice_manager = voice_manager
        self._owner_auth = owner_auth
        self._models_verified = bool(installed_models)
        self._model_thread: QThread | None = None
        self._model_worker: ModelListWorker | None = None
        self._diag_thread: QThread | None = None
        self._diag_worker: MicTestWorker | SpeakerTestWorker | None = None
        self._diag_cancel: threading.Event | None = None
        self._diag_kind: str | None = None
        self._shut_down = False
        self.setObjectName("CompanionSettingsDialog")
        self.setWindowTitle("NEXA Companion & Voice Settings")
        self.setFixedWidth(440)
        self._build_ui(current)
        if self._model_lister is not None and not self._installed_models:
            self.refresh_models()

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

        diag_row = QHBoxLayout()
        self.test_mic_button = QPushButton("Test Microphone", self)
        self.test_mic_button.clicked.connect(self.start_microphone_test)
        self.stop_mic_test_button = QPushButton("Stop Mic Test", self)
        self.stop_mic_test_button.setObjectName("DangerButton")
        self.stop_mic_test_button.hide()
        self.stop_mic_test_button.clicked.connect(self.stop_hardware_test)

        self.test_speaker_button = QPushButton("Test Speaker", self)
        self.test_speaker_button.clicked.connect(self.start_speaker_test)
        self.stop_speaker_test_button = QPushButton("Stop Speaker Test", self)
        self.stop_speaker_test_button.setObjectName("DangerButton")
        self.stop_speaker_test_button.hide()
        self.stop_speaker_test_button.clicked.connect(self.stop_hardware_test)

        has_voice_mgr = self._voice_manager is not None
        self.test_mic_button.setEnabled(has_voice_mgr)
        self.test_speaker_button.setEnabled(has_voice_mgr)

        diag_row.addWidget(self.test_mic_button)
        diag_row.addWidget(self.stop_mic_test_button)
        diag_row.addWidget(self.test_speaker_button)
        diag_row.addWidget(self.stop_speaker_test_button)
        layout.addLayout(diag_row)

        self.mic_level_bar = QProgressBar(self)
        self.mic_level_bar.setRange(0, 100)
        self.mic_level_bar.setValue(0)
        self.mic_level_bar.setFixedHeight(14)
        self.mic_level_bar.setFormat("Mic Level: %p%")
        layout.addWidget(self.mic_level_bar)

        self.diagnostic_status_label = QLabel(
            "Hardware self-tests run only when clicked; microphone audio is never saved to disk.",
            self,
        )
        self.diagnostic_status_label.setObjectName("BrandSubtitle")
        self.diagnostic_status_label.setWordWrap(True)
        layout.addWidget(self.diagnostic_status_label)

        layout.addSpacing(6)
        ai_title = QLabel("Local AI Model (Ollama)", self)
        ai_title.setObjectName("ChatTitleLabel")
        layout.addWidget(ai_title)

        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("Active Model:", self))
        self.model_combo = QComboBox(self)
        self.refresh_models_button = QPushButton("Refresh", self)
        self.refresh_models_button.clicked.connect(self.refresh_models)
        model_row.addWidget(self.model_combo, stretch=1)
        model_row.addWidget(self.refresh_models_button)
        layout.addLayout(model_row)

        self.model_status_label = QLabel("", self)
        self.model_status_label.setObjectName("BrandSubtitle")
        self.model_status_label.setWordWrap(True)
        layout.addWidget(self.model_status_label)
        self._populate_model_combo(self._installed_models, verified=self._models_verified)

        security_row = QHBoxLayout()
        pass_state = (
            "Configured (PBKDF2-SHA256)"
            if (self._owner_auth is not None and self._owner_auth.is_configured)
            else "Not configured"
        )
        self.passcode_status_label = QLabel(f"Owner Passcode: {pass_state}", self)
        self.passcode_status_label.setObjectName("BrandSubtitle")
        self.configure_passcode_button = QPushButton("Set / Change Passcode", self)
        self.configure_passcode_button.setEnabled(self._owner_auth is not None)
        self.configure_passcode_button.clicked.connect(self._on_configure_passcode)
        security_row.addWidget(self.passcode_status_label, stretch=1)
        security_row.addWidget(self.configure_passcode_button)
        layout.addLayout(security_row)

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

    @Slot()
    def _on_configure_passcode(self) -> None:
        if self._owner_auth is None:
            return
        from nexa.ui.owner_passcode_dialog import OwnerPasscodeDialog

        OwnerPasscodeDialog.prompt_setup(self._owner_auth, parent=self)
        pass_state = (
            "Configured (PBKDF2-SHA256)" if self._owner_auth.is_configured else "Not configured"
        )
        self.passcode_status_label.setText(f"Owner Passcode: {pass_state}")

    def _populate_model_combo(
        self,
        models: Sequence[str],
        *,
        verified: bool,
        preferred_selection: str | None = None,
    ) -> None:
        target = preferred_selection or str(self.model_combo.currentData() or self._active_model)
        self.model_combo.clear()
        clean_models = [str(m).strip() for m in models if str(m).strip()]
        if verified:
            if not clean_models:
                self.model_combo.addItem(f"{self._active_model} (active - none installed)", "")
                self.model_status_label.setText(
                    "No locally installed Ollama models found. "
                    "Pull one (e.g. ollama pull qwen2.5:1.5b)."
                )
                return
            for name in clean_models:
                suffix = " (active)" if name == self._active_model else ""
                self.model_combo.addItem(f"{name}{suffix}", name)
            idx = self.model_combo.findData(target)
            if idx < 0:
                idx = self.model_combo.findData(self._active_model)
            self.model_combo.setCurrentIndex(max(0, idx))
            self.model_status_label.setText(
                f"{len(clean_models)} local model(s) ready. Active: {self._active_model}."
            )
            return

        self.model_combo.addItem(f"{self._active_model} (active)", self._active_model)
        self.model_status_label.setText(f"Active local model: {self._active_model}.")

    @Slot()
    def refresh_models(self) -> None:
        """Discover installed local Ollama models off the GUI thread."""
        if self._model_lister is None:
            self.model_status_label.setText(f"Active local model: {self._active_model}.")
            return
        if self._model_thread is not None:
            return
        preferred = str(self.model_combo.currentData() or self._active_model)
        self.refresh_models_button.setEnabled(False)
        self.model_status_label.setText("Loading installed Ollama models...")

        thread = QThread(self)
        worker = ModelListWorker(self._model_lister)
        worker.moveToThread(thread)

        thread.started.connect(worker.run)
        worker.loaded.connect(
            lambda rows, pref=preferred: self._on_models_loaded(rows, preferred=pref)
        )
        worker.failed.connect(self._on_models_failed)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(self._on_model_thread_finished)
        thread.finished.connect(thread.deleteLater)

        self._model_thread = thread
        self._model_worker = worker
        thread.start()

    @Slot(list)
    def _on_models_loaded(self, rows: list[object], *, preferred: str) -> None:
        if self._shut_down:
            return
        models = [str(m).strip() for m in rows if str(m).strip()]
        self._installed_models = models
        self._models_verified = True
        self._populate_model_combo(models, verified=True, preferred_selection=preferred)

    @Slot(str)
    def _on_models_failed(self, error_text: str) -> None:
        if self._shut_down:
            return
        self._models_verified = False
        self._populate_model_combo([], verified=False, preferred_selection=self._active_model)
        self.model_status_label.setText(
            f"{error_text} Keeping active model '{self._active_model}'."
        )

    @Slot()
    def _on_model_thread_finished(self) -> None:
        self._clear_model_thread(self.sender() if isinstance(self.sender(), QThread) else None)

    @Slot()
    def _clear_model_thread(self, finished_thread: QThread | None = None) -> None:
        if finished_thread is None or self._model_thread is finished_thread:
            self._model_thread = None
            self._model_worker = None
            self.refresh_models_button.setEnabled(not self._shut_down)

    def _set_diagnostic_running(self, kind: str | None) -> None:
        self._diag_kind = kind
        active = kind is not None
        has_voice_mgr = self._voice_manager is not None and not self._shut_down
        self.test_mic_button.setEnabled(has_voice_mgr and not active)
        self.test_speaker_button.setEnabled(has_voice_mgr and not active)
        self.mic_combo.setEnabled(not active)
        self.tts_combo.setEnabled(not active)
        self.save_button.setEnabled(not active)
        self.stop_mic_test_button.setVisible(kind == "mic")
        self.stop_mic_test_button.setEnabled(kind == "mic")
        self.stop_speaker_test_button.setVisible(kind == "speaker")
        self.stop_speaker_test_button.setEnabled(kind == "speaker")

    def _drain_finished_diag_thread(self) -> None:
        """Wait briefly for a completed diagnostic QThread to exit its event loop."""
        prev = self._diag_thread
        if prev is not None:
            try:
                if prev.isRunning():
                    prev.quit()
                    prev.wait(1000)
            except RuntimeError:
                pass
            self._diag_thread = None
            self._diag_worker = None
            self._diag_cancel = None

    @Slot()
    def start_microphone_test(self) -> None:
        """Start explicit short microphone capture with live RMS indicator."""
        if self._voice_manager is None or self._diag_kind is not None or self._shut_down:
            return
        self._drain_finished_diag_thread()
        if self._is_busy_callback is not None and self._is_busy_callback():
            self.diagnostic_status_label.setText(
                "Finish active chat, automation, or voice playback before testing the microphone."
            )
            return

        cancel_event = threading.Event()
        self._diag_cancel = cancel_event
        self.mic_level_bar.setValue(0)
        self.diagnostic_status_label.setText(
            "Testing microphone for 2 seconds... Speak normally or click Stop Mic Test."
        )
        self._set_diagnostic_running("mic")

        thread = QThread(self)
        worker = MicTestWorker(
            self._voice_manager,
            device_index=self.mic_combo.currentData(),
            duration_seconds=2.0,
            cancel_event=cancel_event,
        )
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.level_percent.connect(self.mic_level_bar.setValue)
        worker.completed.connect(self._on_diagnostic_completed)
        worker.failed.connect(self._on_diagnostic_failed)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(self._on_diag_thread_finished)
        thread.finished.connect(thread.deleteLater)

        self._diag_thread = thread
        self._diag_worker = worker
        thread.start()

    @Slot()
    def start_speaker_test(self) -> None:
        """Start explicit short local TTS speaker test respecting mute setting."""
        if self._voice_manager is None or self._diag_kind is not None or self._shut_down:
            return
        self._drain_finished_diag_thread()
        if self._is_busy_callback is not None and self._is_busy_callback():
            self.diagnostic_status_label.setText(
                "Finish active chat, automation, or voice operation before testing the speaker."
            )
            return
        if not self.voice_response_checkbox.isChecked():
            self.diagnostic_status_label.setText(
                "Spoken responses are disabled above. "
                "Enable 'Speak AI responses aloud' to test speaker output."
            )
            return
        if self._voice_manager.is_muted:
            self.diagnostic_status_label.setText(
                "Spoken responses are muted (Speak OFF). "
                "Unmute spoken replies or Save first to test speakers."
            )
            return

        cancel_event = threading.Event()
        self._diag_cancel = cancel_event
        self.diagnostic_status_label.setText(
            "Playing short local TTS test phrase on output device..."
        )
        self._set_diagnostic_running("speaker")

        thread = QThread(self)
        worker = SpeakerTestWorker(
            self._voice_manager,
            tts_voice=str(self.tts_combo.currentData() or self._current.tts_voice),
            speech_speed=self.speed_slider.value() / 100.0,
            cancel_event=cancel_event,
        )
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.completed.connect(self._on_diagnostic_completed)
        worker.failed.connect(self._on_diagnostic_failed)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(self._on_diag_thread_finished)
        thread.finished.connect(thread.deleteLater)

        self._diag_thread = thread
        self._diag_worker = worker
        thread.start()

    @Slot()
    def stop_hardware_test(self) -> None:
        """Cancel active microphone or speaker self-test cleanly."""
        if self._diag_cancel is not None:
            self._diag_cancel.set()
        if self._voice_manager is not None:
            if self._diag_kind == "mic":
                self._voice_manager.cancel_recording()
            elif self._diag_kind == "speaker":
                self._voice_manager.stop_speaking(wait=False)
        self.diagnostic_status_label.setText("Stopping hardware test...")

    @Slot(object)
    def _on_diagnostic_completed(self, result: object) -> None:
        if self._shut_down:
            return
        message = str(getattr(result, "message", "") or "Hardware self-test complete.")
        self.diagnostic_status_label.setText(message)
        self._set_diagnostic_running(None)

    @Slot(str)
    def _on_diagnostic_failed(self, error_text: str) -> None:
        if self._shut_down:
            return
        self.diagnostic_status_label.setText(error_text or "Hardware self-test failed.")
        self._set_diagnostic_running(None)

    @Slot()
    def _on_diag_thread_finished(self) -> None:
        self._clear_diag_thread(self.sender() if isinstance(self.sender(), QThread) else None)

    @Slot()
    def _clear_diag_thread(self, finished_thread: QThread | None = None) -> None:
        if finished_thread is None or self._diag_thread is finished_thread:
            self._diag_thread = None
            self._diag_worker = None
            self._diag_cancel = None
            if not self._shut_down:
                self._set_diagnostic_running(None)

    def build_updated_settings(self) -> CompanionSettings:
        """Build a CompanionSettings object from the current widget values."""
        selected_model = str(self.model_combo.currentData() or "").strip()
        resolved_model = selected_model or self._current.ai_model or self._active_model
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
            ai_model=resolved_model,
        )

    @Slot()
    def _on_save(self) -> None:
        selected_model = str(self.model_combo.currentData() or "").strip()
        switching_model = bool(selected_model and selected_model != self._active_model)
        if self._models_verified and not self._installed_models and selected_model == "":
            if switching_model:
                self.model_status_label.setText(
                    "Cannot switch: no local Ollama models are installed."
                )
                return
        if switching_model:
            if self._is_busy_callback is not None and self._is_busy_callback():
                self.model_status_label.setText(
                    "Cannot switch models while chat, automation, or voice is active."
                )
                return
            if self._models_verified and selected_model not in self._installed_models:
                self.model_status_label.setText(
                    f"Model '{selected_model}' is unavailable in local Ollama."
                )
                return
        updated = self.build_updated_settings()
        self.settings_applied.emit(updated)
        self.accept()

    def shutdown_workers(self) -> None:
        """Stop background settings and voice hardware workers cleanly on dialog close."""
        self._shut_down = True
        if self._diag_cancel is not None:
            self._diag_cancel.set()
        if self._voice_manager is not None:
            if self._diag_kind == "mic":
                self._voice_manager.cancel_recording()
            elif self._diag_kind == "speaker":
                self._voice_manager.stop_speaking(wait=False)

        for attr_name in ("_model_thread", "_diag_thread"):
            thread = getattr(self, attr_name)
            if thread is not None:
                try:
                    if thread.isRunning():
                        thread.quit()
                        thread.wait(2500)
                except RuntimeError:
                    pass
                setattr(self, attr_name, None)
        self._model_worker = None
        self._diag_worker = None
        self._diag_cancel = None
        self._diag_kind = None

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        """Clean up dialog worker threads before closing."""
        self.shutdown_workers()
        super().closeEvent(event)

    def reject(self) -> None:  # noqa: D102
        self.shutdown_workers()
        super().reject()

    def accept(self) -> None:  # noqa: D102
        self.shutdown_workers()
        super().accept()
