"""Compact floating Quick Chat popup linked to Phase 1 ChatController and SQLite."""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING

from PySide6.QtCore import QPoint, QRect, Qt, QThread, Signal, Slot
from PySide6.QtGui import QCloseEvent, QGuiApplication, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from nexa.ai.base import AIHealthStatus
from nexa.core.chat_controller import ChatController
from nexa.core.exceptions import NexaError
from nexa.ui.automation_turn import AutomationTurnHelper
from nexa.ui.companion.coordinator import CompanionCoordinator
from nexa.ui.companion.settings import clamp_point_to_rect
from nexa.ui.voice_controls import VoiceBridge, VoiceRecordingBanner
from nexa.ui.widgets import ChatInputEdit, ChatTranscriptWidget
from nexa.ui.workers import ChatStreamWorker

if TYPE_CHECKING:
    from nexa.voice.manager import VoiceManager

logger = logging.getLogger(__name__)


class QuickChatPopup(QFrame):
    """Compact streaming chat popup opened from the desktop companion."""

    open_full_chat_requested = Signal()

    def __init__(
        self,
        controller: ChatController,
        coordinator: CompanionCoordinator,
        *,
        voice_manager: VoiceManager | None = None,
        always_on_top: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._controller = controller
        self._coordinator = coordinator
        self._voice_bridge: VoiceBridge | None = (
            VoiceBridge(voice_manager, coordinator=coordinator, parent=self)
            if voice_manager is not None
            else None
        )
        self._is_streaming_local = False
        self._suppress_self_sync = False
        self._pending_input_source = "text"
        self._cancel_event: threading.Event | None = None
        self._chat_thread: QThread | None = None
        self._chat_worker: ChatStreamWorker | None = None
        self._turn_helper = AutomationTurnHelper(
            controller=controller,
            coordinator=coordinator,
            parent_widget=self,
            parent=self,
        )

        self.setObjectName("QuickChatPopup")
        self.setFixedSize(390, 470)
        self._apply_flags(always_on_top)
        self._build_ui()
        self._escape_shortcut = QShortcut(QKeySequence("Escape"), self)
        self._escape_shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
        self._escape_shortcut.activated.connect(self.handle_escape_shortcut)
        self._connect_coordinator()
        self._connect_voice_bridge()
        self._connect_turn_helper()

    def _apply_flags(self, always_on_top: bool) -> None:
        flags = Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint
        if always_on_top:
            flags |= Qt.WindowType.WindowStaysOnTopHint
        was_visible = self.isVisible()
        self.setWindowFlags(flags)
        if was_visible:
            self.show()

    def set_always_on_top(self, always_on_top: bool) -> None:
        """Update always-on-top window flag dynamically."""
        self._apply_flags(always_on_top)

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        header = QFrame(self)
        header.setObjectName("QuickChatHeader")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(12, 10, 12, 10)
        header_layout.setSpacing(6)

        title = QLabel("NEXA Quick Chat", header)
        title.setObjectName("ChatTitleLabel")

        self.status_label = QLabel(self._controller.active_model, header)
        self.status_label.setObjectName("BrandSubtitle")

        self.full_chat_button = QPushButton("Full Chat", header)
        self.full_chat_button.clicked.connect(self._on_open_full_chat)

        close_btn = QPushButton("×", header)
        close_btn.setFixedWidth(30)
        close_btn.setToolTip("Close Quick Chat")
        close_btn.clicked.connect(self.hide)

        header_layout.addWidget(title)
        header_layout.addWidget(self.status_label, stretch=1)
        header_layout.addWidget(self.full_chat_button)
        header_layout.addWidget(close_btn)

        self.error_banner = QFrame(self)
        self.error_banner.setObjectName("ErrorBanner")
        self.error_banner.hide()
        banner_layout = QHBoxLayout(self.error_banner)
        banner_layout.setContentsMargins(8, 4, 8, 4)
        self.error_label = QLabel("", self.error_banner)
        self.error_label.setObjectName("ErrorBannerLabel")
        self.error_label.setWordWrap(True)
        dismiss_btn = QPushButton("Dismiss", self.error_banner)
        dismiss_btn.clicked.connect(self.hide_error)
        banner_layout.addWidget(self.error_label, stretch=1)
        banner_layout.addWidget(dismiss_btn)

        self.transcript = ChatTranscriptWidget(max_visible_bubbles=30, parent=self)

        self.recording_banner = VoiceRecordingBanner(self)
        if self._voice_bridge is not None:
            self.recording_banner.cancel_requested.connect(self._voice_bridge.cancel_recording)

        self.loading_bar = QProgressBar(self)
        self.loading_bar.setObjectName("LoadingProgress")
        self.loading_bar.setRange(0, 0)
        self.loading_bar.hide()

        composer = QFrame(self)
        composer.setObjectName("ComposerFrame")
        composer_layout = QVBoxLayout(composer)
        composer_layout.setContentsMargins(10, 8, 10, 10)
        composer_layout.setSpacing(6)

        self.loading_label = QLabel("", composer)
        self.loading_label.setObjectName("LoadingLabel")
        self.loading_label.hide()

        row = QHBoxLayout()
        row.setSpacing(6)
        self.input_edit = ChatInputEdit(composer)
        self.input_edit.setFixedHeight(60)
        self.input_edit.send_requested.connect(self.on_send_clicked)

        self.send_button = QPushButton("Send", composer)
        self.send_button.setObjectName("PrimaryButton")
        self.send_button.setMinimumHeight(38)
        self.send_button.clicked.connect(self.on_send_or_stop_clicked)

        row.addWidget(self.input_edit, stretch=1)
        if self._voice_bridge is not None:
            self.mic_button = QPushButton("Mic", composer)
            self.mic_button.setMinimumHeight(38)
            self.mic_button.clicked.connect(self._voice_bridge.toggle_recording)

            self.mute_button = QPushButton(
                "TTS: OFF" if self._voice_bridge.is_muted else "TTS: ON",
                composer,
            )
            self.mute_button.setMinimumHeight(38)
            self.mute_button.setToolTip(
                "Toggle spoken AI replies (ON = speak aloud, OFF = text only)"
            )
            self.mute_button.clicked.connect(self._voice_bridge.toggle_mute)

            self.stop_voice_button = QPushButton("Stop TTS", composer)
            self.stop_voice_button.setObjectName("DangerButton")
            self.stop_voice_button.setMinimumHeight(38)
            self.stop_voice_button.hide()
            self.stop_voice_button.clicked.connect(self._voice_bridge.stop_speaking)

            row.addWidget(self.mic_button)
            row.addWidget(self.mute_button)
            row.addWidget(self.stop_voice_button)
        row.addWidget(self.send_button)

        composer_layout.addWidget(self.loading_label)
        composer_layout.addLayout(row)

        layout.addWidget(header)
        layout.addWidget(self.error_banner)
        layout.addWidget(self.transcript, stretch=1)
        layout.addWidget(self.recording_banner)
        layout.addWidget(self.loading_bar)
        layout.addWidget(composer)

    def _connect_coordinator(self) -> None:
        self._coordinator.conversation_changed.connect(self._on_external_conversation_change)
        self._coordinator.messages_updated.connect(self._on_external_messages_updated)
        self._coordinator.busy_changed.connect(self._on_coordinator_busy_changed)
        self._coordinator.health_updated.connect(self._on_health_updated)
        self._coordinator.mute_changed.connect(self._sync_mute_button)
        self._coordinator.model_changed.connect(self._on_model_changed)

    def _connect_voice_bridge(self) -> None:
        if self._voice_bridge is None:
            return
        self._voice_bridge.recording_started.connect(self._on_voice_recording_started)
        self._voice_bridge.recording_stopped.connect(self._on_voice_recording_stopped)
        self._voice_bridge.transcribing_started.connect(self._on_voice_transcribing_started)
        self._voice_bridge.transcribing_finished.connect(self._on_voice_transcribing_finished)
        self._voice_bridge.transcript_ready.connect(self._on_voice_transcript_ready)
        self._voice_bridge.voice_error.connect(self.show_error)
        self._voice_bridge.speaking_changed.connect(self._on_voice_speaking_changed)
        self._voice_bridge.level_percent_changed.connect(self.recording_banner.set_level_percent)

    def _connect_turn_helper(self) -> None:
        self._turn_helper.chat_fallback_requested.connect(self._start_stream_worker)
        self._turn_helper.assistant_reply_ready.connect(self._on_automation_reply_ready)
        self._turn_helper.turn_cancelled.connect(self._on_automation_cancelled)
        self._turn_helper.turn_failed.connect(self._on_stream_failed)
        self._turn_helper.status_changed.connect(self.loading_label.setText)

    def show_near_anchor(self, anchor_rect: QRect) -> None:
        """Position popup beside/above the companion within screen bounds and show it."""
        self.reload_active_conversation()
        screens = QGuiApplication.screens()
        screen = QGuiApplication.screenAt(anchor_rect.center()) or QGuiApplication.primaryScreen()
        if screen is None and screens:
            screen = screens[0]

        if screen is not None:
            avail = screen.availableGeometry()
            candidate_x = anchor_rect.center().x() - self.width() // 2
            candidate_y = anchor_rect.top() - self.height() - 12
            if candidate_y < avail.top():
                candidate_y = anchor_rect.bottom() + 12
            if candidate_y + self.height() > avail.bottom():
                candidate_y = anchor_rect.top()
                candidate_x = anchor_rect.left() - self.width() - 12
                if candidate_x < avail.left():
                    candidate_x = anchor_rect.right() + 12
            pos = clamp_point_to_rect(
                QPoint(candidate_x, candidate_y),
                self.width(),
                self.height(),
                avail,
            )
            self.move(pos)

        self.show()
        self.raise_()
        self.activateWindow()
        self.input_edit.setFocus()

    def reload_active_conversation(self) -> None:
        """Load current active conversation messages from SQLite."""
        conv_id = self._coordinator.active_conversation_id
        if conv_id is None:
            convs = self._controller.list_conversations(limit=1)
            if convs:
                conv_id = convs[0].id
            else:
                conv_id = self._controller.create_conversation("New Chat").id
            self._coordinator.set_active_conversation(conv_id)

        self.transcript.clear_messages()
        try:
            for msg in self._controller.get_messages(conv_id, limit=30):
                if msg.role in ("user", "assistant"):
                    self.transcript.append_message(msg.role, msg.content)
        except NexaError as exc:
            self.show_error(str(exc))

    @Slot(int)
    def _on_external_conversation_change(self, _conversation_id: int) -> None:
        if self.isVisible() and not self._is_streaming_local:
            self.reload_active_conversation()

    @Slot(int)
    def _on_external_messages_updated(self, conversation_id: int) -> None:
        if (
            self.isVisible()
            and not self._is_streaming_local
            and not self._suppress_self_sync
            and conversation_id == self._coordinator.active_conversation_id
        ):
            self.reload_active_conversation()

    @Slot(bool)
    def _on_coordinator_busy_changed(self, busy: bool) -> None:
        if not self._is_streaming_local:
            self.send_button.setEnabled(not busy)
            self.input_edit.setEnabled(not busy)
            if self._voice_bridge is not None:
                self.mic_button.setEnabled(not busy)

    @Slot(bool)
    def _sync_mute_button(self, muted: bool) -> None:
        if self._voice_bridge is not None:
            self.mute_button.setText("TTS: OFF" if muted else "TTS: ON")

    @Slot(str)
    def _on_model_changed(self, model_name: str) -> None:
        self.status_label.setText(model_name)

    @Slot(object)
    def _on_health_updated(self, status: AIHealthStatus) -> None:
        if status.available and status.model_ready:
            self.status_label.setText(f"Ready ({status.model})")
            return
        if status.available:
            self.status_label.setText("Missing model")
            return
        self.status_label.setText("Ollama Offline")

    @Slot()
    def _on_voice_recording_started(self) -> None:
        self.hide_error()
        self.recording_banner.start_indicator()
        self.mic_button.setText("Stop")
        self.mic_button.setObjectName("MicActiveButton")
        self.mic_button.style().unpolish(self.mic_button)
        self.mic_button.style().polish(self.mic_button)
        self.send_button.setEnabled(False)

    @Slot()
    def _on_voice_recording_stopped(self) -> None:
        self.recording_banner.stop_indicator()
        self.mic_button.setText("Mic")
        self.mic_button.setObjectName("")
        self.mic_button.style().unpolish(self.mic_button)
        self.mic_button.style().polish(self.mic_button)
        self.send_button.setEnabled(True)

    @Slot()
    def _on_voice_transcribing_started(self) -> None:
        self.loading_label.setText("Transcribing voice...")
        self.loading_label.show()
        self.loading_bar.show()
        self.mic_button.setEnabled(False)
        self.send_button.setEnabled(False)

    @Slot()
    def _on_voice_transcribing_finished(self) -> None:
        self.loading_label.hide()
        self.loading_bar.hide()
        self.mic_button.setEnabled(True)
        self.send_button.setEnabled(True)

    @Slot(str)
    def _on_voice_transcript_ready(self, text: str) -> None:
        self._pending_input_source = "voice"
        self.input_edit.setPlainText(text)
        self.on_send_clicked()

    @Slot(bool)
    def _on_voice_speaking_changed(self, speaking: bool) -> None:
        if self._voice_bridge is not None:
            self.stop_voice_button.setVisible(speaking)

    @Slot()
    def _on_open_full_chat(self) -> None:
        self.hide()
        self.open_full_chat_requested.emit()
        self._coordinator.open_full_chat_requested.emit()

    @Slot()
    def on_send_or_stop_clicked(self) -> None:
        """Send prompt or cancel active local stream."""
        if self._is_streaming_local:
            self.cancel_active_stream()
        else:
            self.on_send_clicked()

    @Slot()
    def on_send_clicked(self) -> None:
        """Persist message and stream response in background QThread."""
        if self._is_streaming_local or self._coordinator.is_busy:
            return
        prompt_text = self.input_edit.toPlainText().strip()
        if not prompt_text:
            self.show_error("Please enter a message before sending.")
            return

        self.hide_error()
        target_id = self._coordinator.active_conversation_id or 0
        try:
            conversation, _saved = self._controller.save_user_message(target_id, prompt_text)
        except NexaError as exc:
            self.show_error(str(exc))
            return

        if not self._coordinator.begin_stream(conversation.id):
            self.show_error("NEXA is already responding in another window.")
            return

        source = self._pending_input_source
        self._pending_input_source = "text"
        self.input_edit.clear()
        self.transcript.append_message("user", prompt_text)
        self.transcript.begin_assistant_stream()
        if self._controller.intent_router is not None:
            self._set_streaming_ui(True)
            cancel_event = threading.Event()
            self._cancel_event = cancel_event
            self._turn_helper.start_turn(
                conversation.id,
                prompt_text,
                source=source,
                cancel_event=cancel_event,
            )
            return
        self._start_stream_worker(conversation.id)

    @Slot(int, str, bool)
    def _on_automation_reply_ready(
        self,
        conversation_id: int,
        message_text: str,
        is_error: bool,
    ) -> None:
        self.transcript.append_stream_token(message_text)
        self.transcript.finalize_stream()
        self._set_streaming_ui(False)
        self._cancel_event = None
        if self._voice_bridge is not None and not self._turn_helper.last_reply_suppress_tts:
            self._voice_bridge.speak_text(message_text)
        self._suppress_self_sync = True
        try:
            if is_error:
                self._coordinator.end_stream_error(conversation_id)
                self.show_error(message_text)
            else:
                self._coordinator.end_stream_success(conversation_id)
        finally:
            self._suppress_self_sync = False
        self.input_edit.setFocus()

    @Slot(int)
    def _on_automation_cancelled(self, conversation_id: int) -> None:
        self.transcript.discard_empty_stream()
        self._set_streaming_ui(False)
        self._cancel_event = None
        self._suppress_self_sync = True
        try:
            self._coordinator.end_stream_cancelled(conversation_id)
        finally:
            self._suppress_self_sync = False
        self.input_edit.setFocus()

    def _start_stream_worker(self, conversation_id: int) -> None:
        self._set_streaming_ui(True)
        if self._voice_bridge is not None:
            self._voice_bridge.begin_tts_stream()
        cancel_event = threading.Event()
        self._cancel_event = cancel_event

        thread = QThread(self)
        worker = ChatStreamWorker(
            controller=self._controller,
            conversation_id=conversation_id,
            cancel_event=cancel_event,
        )
        worker.moveToThread(thread)

        thread.started.connect(worker.run)
        worker.chunk_received.connect(self._on_stream_chunk)
        worker.completed.connect(self._on_stream_completed)
        worker.cancelled.connect(self._on_stream_cancelled)
        worker.failed.connect(self._on_stream_failed)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(lambda t=thread: self._clear_chat_thread(t))
        thread.finished.connect(thread.deleteLater)

        self._chat_thread = thread
        self._chat_worker = worker
        thread.start()

    def _set_streaming_ui(self, active: bool) -> None:
        self._is_streaming_local = active
        self.input_edit.setEnabled(not active)
        if self._voice_bridge is not None:
            self.mic_button.setEnabled(not active)
        self.send_button.setText("Stop" if active else "Send")
        if active:
            self.loading_label.setText(f"Thinking with {self._controller.active_model}...")
            self.loading_label.show()
            self.loading_bar.show()
        else:
            self.loading_label.hide()
            self.loading_bar.hide()

    @Slot(str)
    def _on_stream_chunk(self, token: str) -> None:
        self._coordinator.notify_stream_token()
        self.transcript.append_stream_token(token)
        if self._voice_bridge is not None:
            self._voice_bridge.push_tts_token(token)

    @Slot(int, object)
    def _on_stream_completed(self, conversation_id: int, _saved_message: object) -> None:
        self.transcript.finalize_stream()
        self._set_streaming_ui(False)
        self._cancel_event = None
        if self._voice_bridge is not None:
            self._voice_bridge.finish_tts_stream()
        self._suppress_self_sync = True
        try:
            self._coordinator.end_stream_success(conversation_id)
        finally:
            self._suppress_self_sync = False
        self.input_edit.setFocus()

    @Slot(int, object)
    def _on_stream_cancelled(self, conversation_id: int, saved_message: object) -> None:
        if saved_message is None:
            self.transcript.discard_empty_stream()
        else:
            self.transcript.finalize_stream()
        self._set_streaming_ui(False)
        self._cancel_event = None
        if self._voice_bridge is not None:
            self._voice_bridge.stop_speaking()
        self._suppress_self_sync = True
        try:
            self._coordinator.end_stream_cancelled(conversation_id)
        finally:
            self._suppress_self_sync = False
        self.input_edit.setFocus()

    @Slot(int, str)
    def _on_stream_failed(self, conversation_id: int, error_message: str) -> None:
        self.transcript.discard_empty_stream()
        self._set_streaming_ui(False)
        self._cancel_event = None
        if self._voice_bridge is not None:
            self._voice_bridge.stop_speaking()
        self._suppress_self_sync = True
        try:
            self._coordinator.end_stream_error(conversation_id)
        finally:
            self._suppress_self_sync = False
        self.show_error(error_message)
        self.input_edit.setFocus()

    @Slot()
    def _clear_chat_thread(self, finished_thread: QThread | None = None) -> None:
        if finished_thread is None or self._chat_thread is finished_thread:
            self._chat_thread = None
            self._chat_worker = None
            self._cancel_event = None

    def cancel_active_stream(self) -> None:
        """Cancel active Quick Chat stream cleanly."""
        if self._cancel_event is not None:
            self._cancel_event.set()
            self.loading_label.setText("Stopping...")
        if self._voice_bridge is not None:
            self._voice_bridge.stop_speaking()

    @Slot()
    def handle_escape_shortcut(self) -> None:
        """Cancel active Quick Chat work, or hide the popup cleanly without quitting NEXA."""
        if QApplication.activeModalWidget() is not None:
            return
        if self._voice_bridge is not None and self._voice_bridge.is_recording:
            self._voice_bridge.cancel_recording()
            return
        if (
            self._is_streaming_local
            or self._cancel_event is not None
            or self._turn_helper.is_running
        ):
            self.cancel_active_stream()
            return
        if self._voice_bridge is not None and self._voice_bridge.is_speaking:
            self._voice_bridge.stop_speaking()
            return
        self.hide()

    @Slot(str)
    def show_error(self, message: str) -> None:
        """Display inline error banner inside Quick Chat."""
        self.error_label.setText(message)
        self.error_banner.show()

    @Slot()
    def hide_error(self) -> None:
        """Dismiss inline error banner."""
        self.error_banner.hide()
        self.error_label.clear()

    def shutdown(self) -> None:
        """Cancel and wait for active streaming worker threads before exit."""
        self.cancel_active_stream()
        self._turn_helper.shutdown()
        if self._voice_bridge is not None:
            self._voice_bridge.shutdown()
        if self._chat_thread is not None:
            try:
                if self._chat_thread.isRunning():
                    self._chat_thread.quit()
                    self._chat_thread.wait(3000)
            except RuntimeError:
                pass

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        """Clean up active worker on close."""
        self.shutdown()
        super().closeEvent(event)
