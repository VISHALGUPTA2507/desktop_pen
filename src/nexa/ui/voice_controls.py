"""Shared PySide6 voice controls, recording indicator, and TTS stream bridge."""

from __future__ import annotations

import logging
import threading

from PySide6.QtCore import QObject, QThread, QTimer, Signal, Slot
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QWidget,
)

from nexa.core.exceptions import NexaError
from nexa.ui.companion.coordinator import CompanionCoordinator
from nexa.ui.workers import VoiceTranscribeWorker
from nexa.voice.base import RecordedAudio
from nexa.voice.manager import VoiceManager
from nexa.voice.sentence_chunker import SentenceChunker

logger = logging.getLogger(__name__)


class VoiceRecordingBanner(QFrame):
    """Visible recording banner with live RMS meter, elapsed timer, and cancel button."""

    cancel_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("RecordingBanner")
        self._elapsed_quarter_secs = 0

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 6)
        layout.setSpacing(10)

        self.status_label = QLabel("Listening... 0:00", self)
        self.status_label.setObjectName("RecordingLabel")

        self.level_bar = QProgressBar(self)
        self.level_bar.setObjectName("VoiceLevelBar")
        self.level_bar.setRange(0, 100)
        self.level_bar.setTextVisible(False)
        self.level_bar.setFixedHeight(8)

        self.cancel_button = QPushButton("Cancel", self)
        self.cancel_button.clicked.connect(self.cancel_requested.emit)

        layout.addWidget(self.status_label)
        layout.addWidget(self.level_bar, stretch=1)
        layout.addWidget(self.cancel_button)

        self._timer = QTimer(self)
        self._timer.setInterval(250)
        self._timer.timeout.connect(self._on_tick)
        self.hide()

    def start_indicator(self) -> None:
        """Show the banner and reset timer/meter."""
        self._elapsed_quarter_secs = 0
        self.status_label.setText("Listening... 0:00")
        self.level_bar.setValue(0)
        self.show()
        self._timer.start()

    def stop_indicator(self) -> None:
        """Hide the banner and stop the timer."""
        self._timer.stop()
        self.level_bar.setValue(0)
        self.hide()

    @Slot(int)
    def set_level_percent(self, percent: int) -> None:
        """Update RMS progress bar safely from Qt signal."""
        self.level_bar.setValue(max(0, min(100, percent)))

    @Slot()
    def _on_tick(self) -> None:
        self._elapsed_quarter_secs += 1
        secs = self._elapsed_quarter_secs // 4
        mins, rem = divmod(secs, 60)
        self.status_label.setText(f"Listening... {mins}:{rem:02d}")


class VoiceBridge(QObject):
    """Connects a chat view to VoiceManager off the GUI thread."""

    recording_started = Signal()
    recording_stopped = Signal()
    transcribing_started = Signal()
    transcribing_finished = Signal()
    transcript_ready = Signal(str)
    voice_error = Signal(str)
    speaking_changed = Signal(bool)
    level_percent_changed = Signal(int)

    _internal_max_duration = Signal()
    _internal_speech_error = Signal(int, str)
    _internal_speech_finished = Signal(int)

    def __init__(
        self,
        voice_manager: VoiceManager,
        coordinator: CompanionCoordinator | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._voice = voice_manager
        self._coordinator = coordinator
        self._chunker = SentenceChunker()
        self._stt_thread: QThread | None = None
        self._stt_worker: VoiceTranscribeWorker | None = None
        self._stt_cancel: threading.Event | None = None
        self._speech_active = False
        self._speech_session_id = 0
        self._shut_down = False

        self._internal_max_duration.connect(self.stop_and_transcribe)
        self._internal_speech_error.connect(self._on_speech_error)
        self._internal_speech_finished.connect(self._on_speech_finished)
        self.destroyed.connect(self._mark_shut_down)

    @property
    def is_recording(self) -> bool:
        return self._voice.is_recording

    @property
    def is_transcribing(self) -> bool:
        return self._stt_thread is not None

    @property
    def is_speaking(self) -> bool:
        return self._voice.is_speaking

    @property
    def is_muted(self) -> bool:
        return self._voice.is_muted

    @Slot()
    def toggle_recording(self) -> None:
        """Start explicit mic recording or stop and transcribe."""
        if self._voice.is_recording:
            self.stop_and_transcribe()
        else:
            self.start_recording()

    def start_recording(self) -> None:
        """Open microphone only on explicit user action."""
        if self._voice.is_recording or self.is_transcribing:
            return
        if self._coordinator is not None and self._coordinator.is_busy:
            self.voice_error.emit("Wait for the current response before recording.")
            return

        if self._voice.is_speaking:
            self.stop_speaking()

        try:
            self._voice.start_recording(
                explicit_user_action=True,
                on_level=self._on_audio_level_from_callback,
                on_max_duration=self._internal_max_duration.emit,
            )
        except NexaError as exc:
            self.voice_error.emit(str(exc))
            return

        if self._coordinator is not None:
            self._coordinator.begin_listening()
        self.recording_started.emit()

    @Slot()
    def stop_and_transcribe(self) -> None:
        """Stop microphone capture and transcribe in a QThread."""
        if not self._voice.is_recording:
            return
        recorded = self._voice.stop_recording()
        self.recording_stopped.emit()
        if self._coordinator is not None:
            self._coordinator.end_listening(restore_idle=True)

        if recorded.duration_seconds < 0.2 or len(recorded.pcm_int16) < 2:
            self.voice_error.emit("No speech detected (recording too short).")
            return
        self._start_transcribe_worker(recorded)

    @Slot()
    def cancel_recording(self) -> None:
        """Abort active capture and discard buffered audio immediately."""
        if self._voice.is_recording:
            self._voice.cancel_recording()
            self.recording_stopped.emit()
            if self._coordinator is not None:
                self._coordinator.end_listening(restore_idle=True)
        if self._stt_cancel is not None:
            self._stt_cancel.set()

    def _on_audio_level_from_callback(self, rms: float) -> None:
        percent = int(min(100.0, max(0.0, rms * 400.0)))
        self.level_percent_changed.emit(percent)

    def _start_transcribe_worker(self, audio: RecordedAudio) -> None:
        self.transcribing_started.emit()
        cancel_event = threading.Event()
        self._stt_cancel = cancel_event

        thread = QThread(self)
        worker = VoiceTranscribeWorker(self._voice, audio, cancel_event)
        worker.moveToThread(thread)

        thread.started.connect(worker.run)
        worker.transcribed.connect(self._on_transcribed)
        worker.no_speech.connect(self._on_no_speech)
        worker.failed.connect(self._on_transcribe_failed)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(self._clear_stt_thread)
        thread.finished.connect(thread.deleteLater)

        self._stt_thread = thread
        self._stt_worker = worker
        thread.start()

    @Slot(str)
    def _on_transcribed(self, text: str) -> None:
        self.transcribing_finished.emit()
        self.transcript_ready.emit(text)

    @Slot()
    def _on_no_speech(self) -> None:
        self.transcribing_finished.emit()
        self.voice_error.emit("No clear speech detected. Please try speaking closer to the mic.")

    @Slot(str)
    def _on_transcribe_failed(self, message: str) -> None:
        self.transcribing_finished.emit()
        self.voice_error.emit(message)

    @Slot()
    def _clear_stt_thread(self) -> None:
        self._stt_thread = None
        self._stt_worker = None
        self._stt_cancel = None

    def _mark_shut_down(self) -> None:
        self._shut_down = True

    def _safe_emit_speech_error(self, session_id: int, message: str) -> None:
        if not self._shut_down:
            self._internal_speech_error.emit(session_id, message)

    def _safe_emit_speech_finished(self, session_id: int) -> None:
        if not self._shut_down:
            self._internal_speech_finished.emit(session_id)

    def begin_tts_stream(self) -> None:
        """Reset sentence chunker and start background TTS consumer if unmuted."""
        self._chunker = SentenceChunker()
        if self._voice.is_muted or self._shut_down:
            return
        self._speech_session_id += 1
        session_id = self._speech_session_id
        try:
            self._speech_active = True
            self._voice.begin_speech_session(
                on_error=lambda msg: self._safe_emit_speech_error(session_id, msg),
                on_finished=lambda: self._safe_emit_speech_finished(session_id),
            )
            self.speaking_changed.emit(True)
            if self._coordinator is not None:
                self._coordinator.notify_speaking_changed(True)
        except NexaError as exc:
            self._speech_active = False
            self.voice_error.emit(str(exc))

    def push_tts_token(self, token: str) -> None:
        """Push streamed LLM token through sentence chunker to TTS worker."""
        if self._voice.is_muted or not self._speech_active:
            return
        for sentence in self._chunker.push(token):
            self._voice.enqueue_speech_sentence(sentence)

    def finish_tts_stream(self) -> None:
        """Flush any trailing text to TTS and signal stream end."""
        if not self._speech_active:
            return
        for sentence in self._chunker.flush():
            self._voice.enqueue_speech_sentence(sentence)
        self._voice.finish_speech_session()

    def speak_text(self, text: str) -> None:
        """Speak a completed response (e.g. automation feedback) via Piper TTS if unmuted."""
        clean = text.strip()
        if not clean or self._voice.is_muted or self._shut_down:
            return
        self.begin_tts_stream()
        self.push_tts_token(clean)
        self.finish_tts_stream()

    @Slot()
    def stop_speaking(self) -> None:
        """Immediately stop TTS synthesis and audio playback without blocking GUI thread."""
        self._speech_session_id += 1
        self._chunker = SentenceChunker()
        self._voice.stop_speaking()
        if self._speech_active:
            self._speech_active = False
            self.speaking_changed.emit(False)
            if self._coordinator is not None:
                self._coordinator.notify_speaking_changed(False)

    @Slot(int, str)
    def _on_speech_error(self, session_id: int, message: str) -> None:
        if session_id == self._speech_session_id:
            self.voice_error.emit(message)

    @Slot(int)
    def _on_speech_finished(self, session_id: int) -> None:
        if session_id != self._speech_session_id:
            return
        if self._speech_active:
            self._speech_active = False
            self.speaking_changed.emit(False)
            if self._coordinator is not None:
                self._coordinator.notify_speaking_changed(False)

    @Slot()
    def toggle_mute(self) -> None:
        """Toggle text-only vs spoken-response mode."""
        new_muted = not self._voice.is_muted
        self._voice.set_muted(new_muted)
        if new_muted:
            self.stop_speaking()
        if self._coordinator is not None:
            self._coordinator.notify_mute_changed(new_muted)

    def shutdown(self) -> None:
        """Cancel recording/STT/TTS threads cleanly on window exit."""
        self._shut_down = True
        self.cancel_recording()
        self.stop_speaking()
        if self._stt_thread is not None:
            try:
                if self._stt_thread.isRunning():
                    self._stt_thread.quit()
                    self._stt_thread.wait(3000)
            except RuntimeError:
                pass
