"""Main PySide6 desktop window for NEXA."""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, QThread, Slot
from PySide6.QtGui import QCloseEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from nexa.ai.base import AIHealthStatus
from nexa.core.chat_controller import ChatController
from nexa.core.exceptions import NexaError
from nexa.storage.models import ConversationRecord
from nexa.ui.activity_panel import ActivityPanel
from nexa.ui.automation_turn import AutomationTurnHelper
from nexa.ui.document_summary_panel import DocumentSummaryPanel
from nexa.ui.phase5_panels import MemoryPanel, RemindersPanel, TasksPanel
from nexa.ui.voice_controls import VoiceBridge, VoiceRecordingBanner
from nexa.ui.widgets import ChatInputEdit, ChatTranscriptWidget
from nexa.ui.workers import ChatStreamWorker, HealthCheckWorker

if TYPE_CHECKING:
    from nexa.memory.service import MemoryService
    from nexa.reminders.service import ReminderService
    from nexa.storage.repositories import AuditLogRepository
    from nexa.tasks.service import TaskService
    from nexa.ui.companion.coordinator import CompanionCoordinator
    from nexa.voice.manager import VoiceManager

logger = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    """NEXA desktop chat window decoupled from AI and database internals."""

    def __init__(
        self,
        controller: ChatController,
        *,
        coordinator: CompanionCoordinator | None = None,
        voice_manager: VoiceManager | None = None,
        memory_service: MemoryService | None = None,
        task_service: TaskService | None = None,
        reminder_service: ReminderService | None = None,
        audit_repository: AuditLogRepository | None = None,
        minimize_to_tray: bool = False,
        auto_check_health: bool = True,
        rename_callback: Callable[[str], str | None] | None = None,
        export_path_callback: Callable[[str], str | None] | None = None,
        doc_browse_callback: Callable[[], str | None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._controller = controller
        self._coordinator = coordinator
        self._voice_manager = voice_manager
        self._memory_service = memory_service or controller.memory_service
        auto_coord = controller.automation_coordinator
        self._task_service = task_service or (
            auto_coord.task_service if auto_coord is not None else None
        )
        self._reminder_service = reminder_service or (
            auto_coord.reminder_service if auto_coord is not None else None
        )
        self._audit_repository = audit_repository or (
            auto_coord.audit_repository if auto_coord is not None else None
        )
        self._auto_check_health = auto_check_health
        self._rename_callback = rename_callback
        self._export_path_callback = export_path_callback
        self._doc_browse_callback = doc_browse_callback
        self.memory_panel: MemoryPanel | None = None
        self.tasks_panel: TasksPanel | None = None
        self.reminders_panel: RemindersPanel | None = None
        self.documents_panel: DocumentSummaryPanel | None = None
        self.activity_panel: ActivityPanel | None = None
        self._nav_buttons: dict[str, QPushButton] = {}
        self._voice_bridge: VoiceBridge | None = (
            VoiceBridge(voice_manager, coordinator=coordinator, parent=self)
            if voice_manager is not None
            else None
        )
        self._minimize_to_tray = minimize_to_tray
        self._force_quit = False
        self._current_conversation_id: int | None = None
        self._is_streaming = False
        self._suppress_self_sync = False
        self._pending_input_source = "text"
        self._cancel_event: threading.Event | None = None
        self._shortcuts: list[QShortcut] = []
        self._chat_thread: QThread | None = None
        self._chat_worker: ChatStreamWorker | None = None
        self._health_thread: QThread | None = None
        self._health_worker: HealthCheckWorker | None = None
        self._turn_helper = AutomationTurnHelper(
            controller=controller,
            coordinator=coordinator,
            parent_widget=self,
            parent=self,
        )

        self.setWindowTitle("NEXA — Local AI Desktop Companion")
        self.resize(1040, 700)
        self.setMinimumSize(780, 540)

        self._build_ui()
        self._setup_shortcuts()
        self._connect_coordinator()
        self._connect_voice_bridge()
        self._connect_turn_helper()
        self._load_initial_state()
        if auto_check_health:
            self.refresh_health()

    def set_minimize_to_tray(self, enabled: bool) -> None:
        """Enable or disable hiding to system tray on close."""
        self._minimize_to_tray = enabled

    def _connect_coordinator(self) -> None:
        if self._coordinator is None:
            return
        self._coordinator.messages_updated.connect(self._on_external_messages_updated)
        self._coordinator.conversation_changed.connect(self._on_external_conversation_changed)
        self._coordinator.busy_changed.connect(self._on_external_busy_changed)
        self._coordinator.mute_changed.connect(self._sync_mute_button)
        self._coordinator.reminder_triggered.connect(self._on_reminder_triggered)
        self._coordinator.phase5_data_changed.connect(self._on_phase5_data_changed)
        self._coordinator.audit_data_changed.connect(self._on_audit_data_changed)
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
        if self._coordinator is None:
            self._turn_helper.audit_data_changed.connect(self._on_audit_data_changed)

    def _build_ui(self) -> None:
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.setHandleWidth(1)

        sidebar = self._build_sidebar()
        chat_pane = self._build_chat_pane()

        splitter.addWidget(sidebar)
        splitter.addWidget(chat_pane)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([260, 780])
        self.setCentralWidget(splitter)

    def _build_sidebar(self) -> QWidget:
        panel = QWidget(self)
        panel.setObjectName("SidebarPanel")
        panel.setMinimumWidth(220)
        panel.setMaximumWidth(320)

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(14, 16, 14, 14)
        layout.setSpacing(10)

        brand = QLabel("NEXA", panel)
        brand.setObjectName("BrandTitle")
        subtitle = QLabel("Local AI Desktop Companion", panel)
        subtitle.setObjectName("BrandSubtitle")

        self.new_chat_button = QPushButton("+ New Chat", panel)
        self.new_chat_button.setObjectName("PrimaryButton")
        self.new_chat_button.setToolTip("Start a new conversation (Ctrl+N)")
        self.new_chat_button.clicked.connect(self.on_new_chat_clicked)

        self.conversation_search_input = QLineEdit(panel)
        self.conversation_search_input.setPlaceholderText("Search chats... (Ctrl+F)")
        self.conversation_search_input.setToolTip("Search saved conversations (Ctrl+F)")
        self.conversation_search_input.setClearButtonEnabled(True)
        self.conversation_search_input.textChanged.connect(self._on_conversation_search_changed)

        self.conversation_list = QListWidget(panel)
        self.conversation_list.setObjectName("ConversationList")
        self.conversation_list.currentItemChanged.connect(self._on_conversation_selected)

        action_row = QHBoxLayout()
        action_row.setSpacing(6)
        self.rename_chat_button = QPushButton("Rename", panel)
        self.rename_chat_button.clicked.connect(self.on_rename_chat_clicked)
        self.export_chat_button = QPushButton("Export", panel)
        self.export_chat_button.clicked.connect(self.on_export_chat_clicked)
        action_row.addWidget(self.rename_chat_button)
        action_row.addWidget(self.export_chat_button)

        self.delete_chat_button = QPushButton("Delete Selected Chat", panel)
        self.delete_chat_button.setObjectName("DangerButton")
        self.delete_chat_button.clicked.connect(self.on_delete_chat_clicked)

        self.model_badge = QLabel(f"Model: {self._controller.active_model}", panel)
        self.model_badge.setObjectName("ModelBadge")

        layout.addWidget(brand)
        layout.addWidget(subtitle)
        layout.addSpacing(4)
        layout.addWidget(self.new_chat_button)
        layout.addWidget(self.conversation_search_input)
        layout.addWidget(self.conversation_list, stretch=1)
        layout.addLayout(action_row)
        layout.addWidget(self.delete_chat_button)
        layout.addWidget(self.model_badge)
        return panel

    def _build_chat_pane(self) -> QWidget:
        pane = QWidget(self)
        layout = QVBoxLayout(pane)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        header = QFrame(pane)
        header.setObjectName("HeaderBar")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(18, 12, 18, 12)

        self.chat_title_label = QLabel("New Chat", header)
        self.chat_title_label.setObjectName("ChatTitleLabel")

        self.status_pill = QLabel("Checking Ollama...", header)
        self.status_pill.setObjectName("StatusPill")

        self.refresh_button = QPushButton("Refresh", header)
        self.refresh_button.clicked.connect(self.refresh_health)

        header_layout.addWidget(self.chat_title_label, stretch=1)
        header_layout.addWidget(self.status_pill)
        header_layout.addWidget(self.refresh_button)

        if self._coordinator is not None:
            self.companion_toggle_button = QPushButton("Companion", header)
            self.companion_toggle_button.clicked.connect(
                self._coordinator.toggle_companion_requested.emit
            )
            self.settings_button = QPushButton("Settings", header)
            self.settings_button.clicked.connect(self._coordinator.settings_requested.emit)
            header_layout.addWidget(self.companion_toggle_button)
            header_layout.addWidget(self.settings_button)

        self.error_banner = QFrame(pane)
        self.error_banner.setObjectName("ErrorBanner")
        self.error_banner.hide()
        banner_layout = QHBoxLayout(self.error_banner)
        banner_layout.setContentsMargins(10, 6, 10, 6)
        self.error_label = QLabel("", self.error_banner)
        self.error_label.setObjectName("ErrorBannerLabel")
        self.error_label.setWordWrap(True)
        dismiss_btn = QPushButton("Dismiss", self.error_banner)
        dismiss_btn.clicked.connect(self.hide_error)
        banner_layout.addWidget(self.error_label, stretch=1)
        banner_layout.addWidget(dismiss_btn)

        self.reminder_banner = QFrame(pane)
        self.reminder_banner.setObjectName("ReminderBanner")
        self.reminder_banner.hide()
        rem_layout = QHBoxLayout(self.reminder_banner)
        rem_layout.setContentsMargins(10, 6, 10, 6)
        self.reminder_label = QLabel("", self.reminder_banner)
        self.reminder_label.setObjectName("ReminderBannerLabel")
        self.reminder_label.setWordWrap(True)
        rem_dismiss_btn = QPushButton("Dismiss", self.reminder_banner)
        rem_dismiss_btn.clicked.connect(self.hide_reminder_notification)
        rem_layout.addWidget(self.reminder_label, stretch=1)
        rem_layout.addWidget(rem_dismiss_btn)

        self.transcript = ChatTranscriptWidget(parent=pane)

        self.recording_banner = VoiceRecordingBanner(pane)
        if self._voice_bridge is not None:
            self.recording_banner.cancel_requested.connect(self._voice_bridge.cancel_recording)

        self.loading_bar = QProgressBar(pane)
        self.loading_bar.setObjectName("LoadingProgress")
        self.loading_bar.setRange(0, 0)
        self.loading_bar.hide()

        composer = QFrame(pane)
        composer.setObjectName("ComposerFrame")
        composer_layout = QVBoxLayout(composer)
        composer_layout.setContentsMargins(16, 10, 16, 14)
        composer_layout.setSpacing(8)

        self.loading_label = QLabel("", composer)
        self.loading_label.setObjectName("LoadingLabel")
        self.loading_label.hide()

        input_row = QHBoxLayout()
        input_row.setSpacing(8)

        self.input_edit = ChatInputEdit(composer)
        self.input_edit.send_requested.connect(self.on_send_clicked)

        self.send_button = QPushButton("Send", composer)
        self.send_button.setObjectName("PrimaryButton")
        self.send_button.setMinimumHeight(42)
        self.send_button.setToolTip("Send message (Enter or Ctrl+Enter; Escape to cancel)")
        self.send_button.clicked.connect(self.on_send_or_stop_clicked)

        input_row.addWidget(self.input_edit, stretch=1)

        if self._voice_bridge is not None:
            self.mic_button = QPushButton("Mic", composer)
            self.mic_button.setMinimumHeight(42)
            self.mic_button.setToolTip("Click to speak; click again to stop and send")
            self.mic_button.clicked.connect(self._voice_bridge.toggle_recording)

            self.mute_button = QPushButton(
                "Speak: OFF" if self._voice_bridge.is_muted else "Speak: ON",
                composer,
            )
            self.mute_button.setMinimumHeight(42)
            self.mute_button.setToolTip(
                "Toggle spoken AI replies (ON = speak aloud, OFF = text only)"
            )
            self.mute_button.clicked.connect(self._voice_bridge.toggle_mute)

            self.stop_voice_button = QPushButton("Stop Voice", composer)
            self.stop_voice_button.setObjectName("DangerButton")
            self.stop_voice_button.setMinimumHeight(42)
            self.stop_voice_button.hide()
            self.stop_voice_button.clicked.connect(self._voice_bridge.stop_speaking)

            input_row.addWidget(self.mic_button)
            input_row.addWidget(self.mute_button)
            input_row.addWidget(self.stop_voice_button)

        input_row.addWidget(self.send_button)

        composer_layout.addWidget(self.loading_label)
        composer_layout.addLayout(input_row)

        layout.addWidget(header)
        layout.addWidget(self.error_banner)
        layout.addWidget(self.reminder_banner)

        chat_view = QWidget(pane)
        chat_view_layout = QVBoxLayout(chat_view)
        chat_view_layout.setContentsMargins(0, 0, 0, 0)
        chat_view_layout.setSpacing(0)
        chat_view_layout.addWidget(self.transcript, stretch=1)
        chat_view_layout.addWidget(self.recording_banner)
        chat_view_layout.addWidget(self.loading_bar)
        chat_view_layout.addWidget(composer)

        self.workspace_stack = QStackedWidget(pane)
        self.workspace_stack.addWidget(chat_view)

        has_panels = self._controller.automation_coordinator is not None or any(
            svc is not None
            for svc in (
                self._memory_service,
                self._task_service,
                self._reminder_service,
                self._audit_repository,
            )
        )
        if has_panels:
            nav_bar = QFrame(pane)
            nav_bar.setObjectName("HeaderBar")
            nav_layout = QHBoxLayout(nav_bar)
            nav_layout.setContentsMargins(16, 6, 16, 6)
            nav_layout.setSpacing(8)
            self._add_nav_button(nav_layout, nav_bar, "chat", "Chat", 0)

            if self._memory_service is not None:
                self.memory_panel = MemoryPanel(self._memory_service, parent=pane)
                mem_idx = self.workspace_stack.addWidget(self.memory_panel)
                self._add_nav_button(nav_layout, nav_bar, "memory", "Memory", mem_idx)

            if self._task_service is not None:
                self.tasks_panel = TasksPanel(self._task_service, parent=pane)
                task_idx = self.workspace_stack.addWidget(self.tasks_panel)
                self._add_nav_button(nav_layout, nav_bar, "tasks", "Tasks", task_idx)

            if self._reminder_service is not None:
                self.reminders_panel = RemindersPanel(
                    self._reminder_service,
                    task_service=self._task_service,
                    parent=pane,
                )
                rem_idx = self.workspace_stack.addWidget(self.reminders_panel)
                self._add_nav_button(nav_layout, nav_bar, "reminders", "Reminders", rem_idx)

            if self._controller.automation_coordinator is not None:
                self.documents_panel = DocumentSummaryPanel(
                    self._controller.automation_coordinator,
                    browse_callback=self._doc_browse_callback,
                    parent=pane,
                )
                self.documents_panel.audit_data_changed.connect(self._on_audit_data_changed)
                doc_idx = self.workspace_stack.addWidget(self.documents_panel)
                self._add_nav_button(nav_layout, nav_bar, "documents", "Documents", doc_idx)

            if self._audit_repository is not None:
                self.activity_panel = ActivityPanel(
                    self._audit_repository,
                    auto_load=self._auto_check_health,
                    parent=pane,
                )
                act_idx = self.workspace_stack.addWidget(self.activity_panel)
                self._add_nav_button(nav_layout, nav_bar, "activity", "Activity", act_idx)

            if self.tasks_panel is not None and self.reminders_panel is not None:
                self.tasks_panel.tasks_changed.connect(self.reminders_panel.refresh)

            nav_layout.addStretch(1)
            layout.addWidget(nav_bar)
            self._set_active_nav("chat")

        layout.addWidget(self.workspace_stack, stretch=1)
        return pane

    def _add_nav_button(
        self,
        nav_layout: QHBoxLayout,
        parent: QWidget,
        key: str,
        label: str,
        stack_index: int,
    ) -> None:
        btn = QPushButton(label, parent)
        btn.setObjectName("NavTabButton")
        shortcut_hints = {
            "memory": "Memory view (Ctrl+Shift+M)",
            "tasks": "Tasks view (Ctrl+Shift+T)",
            "reminders": "Reminders view (Ctrl+Shift+R)",
            "activity": "Activity log view (Ctrl+Shift+A)",
        }
        if key in shortcut_hints:
            btn.setToolTip(shortcut_hints[key])
        btn.clicked.connect(lambda _=False, idx=stack_index, k=key: self.switch_view(idx, k))
        nav_layout.addWidget(btn)
        self._nav_buttons[key] = btn

    def _register_shortcut(
        self,
        key_sequence: str,
        callback: Callable[[], None],
    ) -> QShortcut:
        shortcut = QShortcut(QKeySequence(key_sequence), self)
        shortcut.setContext(Qt.ShortcutContext.WindowShortcut)

        def _guarded() -> None:
            if QApplication.activeModalWidget() is not None:
                return
            callback()

        shortcut.activated.connect(_guarded)
        self._shortcuts.append(shortcut)
        return shortcut

    def _setup_shortcuts(self) -> None:
        """Bind safe application keyboard shortcuts guarded against active modal dialogs."""
        self._register_shortcut("Ctrl+N", self._shortcut_new_chat)
        self._register_shortcut("Ctrl+F", self._shortcut_focus_search)
        self._register_shortcut("Escape", self.handle_escape_shortcut)
        self._register_shortcut("Ctrl+Shift+M", lambda: self._switch_to_tab("memory"))
        self._register_shortcut("Ctrl+Shift+T", lambda: self._switch_to_tab("tasks"))
        self._register_shortcut("Ctrl+Shift+A", lambda: self._switch_to_tab("activity"))
        self._register_shortcut("Ctrl+Shift+R", lambda: self._switch_to_tab("reminders"))

    def _switch_to_tab(self, key: str) -> None:
        btn = self._nav_buttons.get(key)
        if btn is not None and btn.isEnabled():
            btn.click()

    @Slot()
    def _shortcut_new_chat(self) -> None:
        self._switch_to_tab("chat")
        if not self._is_streaming and self.new_chat_button.isEnabled():
            self.on_new_chat_clicked()
            self.input_edit.setFocus()

    @Slot()
    def _shortcut_focus_search(self) -> None:
        if self.conversation_search_input.isEnabled():
            self.conversation_search_input.setFocus()
            self.conversation_search_input.selectAll()

    @Slot()
    def handle_escape_shortcut(self) -> None:
        """Cancel active response, voice, or summarization cleanly without exiting NEXA."""
        if QApplication.activeModalWidget() is not None:
            return
        if self._voice_bridge is not None and self._voice_bridge.is_recording:
            self._voice_bridge.cancel_recording()
            return
        if self._is_streaming or self._cancel_event is not None or self._turn_helper.is_running:
            self.cancel_active_stream()
            return
        if self.documents_panel is not None and self.documents_panel.is_busy:
            self.documents_panel.cancel_summarization()
            return
        if self._voice_bridge is not None and self._voice_bridge.is_speaking:
            self._voice_bridge.stop_speaking()

    def _set_active_nav(self, active_key: str) -> None:
        for key, btn in self._nav_buttons.items():
            btn.setProperty("active", key == active_key)
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def switch_view(self, stack_index: int, key: str | None = None) -> None:
        """Switch between Chat, Memory, Tasks, and Reminders panels cleanly."""
        self.workspace_stack.setCurrentIndex(stack_index)
        if key:
            self._set_active_nav(key)
        current = self.workspace_stack.currentWidget()
        if hasattr(current, "refresh"):
            current.refresh()  # type: ignore[attr-defined]

    @Slot(str)
    def _on_phase5_data_changed(self, domain: str) -> None:
        if domain in {"memory", "all"} and self.memory_panel is not None:
            self.memory_panel.refresh()
        if domain in {"tasks", "all"} and self.tasks_panel is not None:
            self.tasks_panel.refresh()
        if domain in {"reminders", "tasks", "all"} and self.reminders_panel is not None:
            self.reminders_panel.refresh()

    @Slot()
    def _on_audit_data_changed(self) -> None:
        if self.activity_panel is not None:
            self.activity_panel.refresh()

    @Slot(str)
    def _on_model_changed(self, model_name: str) -> None:
        self.model_badge.setText(f"Model: {model_name}")
        self.refresh_health()

    def _load_initial_state(self) -> None:
        conversations = self._controller.list_conversations()
        if not conversations:
            created = self._controller.create_conversation("New Chat")
            conversations = [created]
        self._populate_conversation_list(conversations, select_id=conversations[0].id)

    def _populate_conversation_list(
        self,
        conversations: list[ConversationRecord],
        *,
        select_id: int | None = None,
    ) -> None:
        self.conversation_list.blockSignals(True)
        self.conversation_list.clear()
        target_row = 0
        for index, conv in enumerate(conversations):
            item = QListWidgetItem(conv.title)
            item.setData(Qt.ItemDataRole.UserRole, conv.id)
            self.conversation_list.addItem(item)
            if select_id is not None and conv.id == select_id:
                target_row = index
        self.conversation_list.blockSignals(False)

        if self.conversation_list.count() > 0:
            self.conversation_list.setCurrentRow(target_row)
            selected = self.conversation_list.currentItem()
            if selected is not None:
                self._load_conversation(int(selected.data(Qt.ItemDataRole.UserRole)))

    def _load_conversation(self, conversation_id: int) -> None:
        self._current_conversation_id = conversation_id
        if self._coordinator is not None:
            self._coordinator.set_active_conversation(conversation_id)
        self.transcript.clear_messages()
        current_item = self.conversation_list.currentItem()
        if current_item is not None:
            self.chat_title_label.setText(current_item.text())
        try:
            messages = self._controller.get_messages(conversation_id)
            for msg in messages:
                if msg.role in ("user", "assistant"):
                    self.transcript.append_message(msg.role, msg.content)
        except NexaError as exc:
            self.show_error(str(exc))

    @Slot(int)
    def _on_external_messages_updated(self, conversation_id: int) -> None:
        if self._is_streaming or self._suppress_self_sync:
            return
        conversations = self._controller.list_conversations()
        select_id = (
            conversation_id
            if self._current_conversation_id is None
            else self._current_conversation_id
        )
        self._populate_conversation_list(conversations, select_id=select_id)

    @Slot(int)
    def _on_external_conversation_changed(self, conversation_id: int) -> None:
        if self._is_streaming or conversation_id == self._current_conversation_id:
            return
        conversations = self._controller.list_conversations()
        self._populate_conversation_list(conversations, select_id=conversation_id)

    @Slot(bool)
    def _on_external_busy_changed(self, busy: bool) -> None:
        if not self._is_streaming:
            self.send_button.setEnabled(not busy)
            self.input_edit.setEnabled(not busy)
            if self._voice_bridge is not None:
                self.mic_button.setEnabled(not busy)

    @Slot(bool)
    def _sync_mute_button(self, muted: bool) -> None:
        if self._voice_bridge is not None:
            self.mute_button.setText("Speak: OFF" if muted else "Speak: ON")

    @Slot()
    def _on_voice_recording_started(self) -> None:
        self.hide_error()
        self.recording_banner.start_indicator()
        self.mic_button.setText("Stop Mic")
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
        self.loading_label.setText("Transcribing voice on CPU...")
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
    def refresh_health(self) -> None:
        """Run an asynchronous Ollama health check."""
        if self._health_thread is not None and self._health_thread.isRunning():
            return
        self._set_status_pill("Checking Ollama...", "warning")
        self.refresh_button.setEnabled(False)

        thread = QThread(self)
        worker = HealthCheckWorker(self._controller)
        worker.moveToThread(thread)

        thread.started.connect(worker.run)
        worker.completed.connect(self._on_health_completed)
        worker.failed.connect(self._on_health_failed)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(lambda t=thread: self._clear_health_thread(t))
        thread.finished.connect(thread.deleteLater)

        self._health_thread = thread
        self._health_worker = worker
        thread.start()

    @Slot(object)
    def _on_health_completed(self, status: AIHealthStatus) -> None:
        self.refresh_button.setEnabled(True)
        if self._coordinator is not None:
            self._coordinator.notify_health(status)
        if status.available and status.model_ready:
            self._set_status_pill(status.message, "ready")
            return
        if status.available:
            self._set_status_pill(f"Missing model: {status.model}", "warning")
            self.show_error(status.message)
            return
        self._set_status_pill("Ollama Offline", "offline")
        self.show_error(status.message)

    @Slot(str)
    def _on_health_failed(self, error_message: str) -> None:
        self.refresh_button.setEnabled(True)
        self._set_status_pill("Ollama Error", "offline")
        self.show_error(error_message)

    @Slot()
    def _clear_health_thread(self, finished_thread: QThread | None = None) -> None:
        if finished_thread is None or self._health_thread is finished_thread:
            self._health_thread = None
            self._health_worker = None

    def _set_status_pill(self, text: str, state: str) -> None:
        self.status_pill.setText(text)
        self.status_pill.setProperty("status", state)
        self.status_pill.style().unpolish(self.status_pill)
        self.status_pill.style().polish(self.status_pill)

    @Slot(str)
    def show_error(self, message: str) -> None:
        """Display a non-blocking inline error banner."""
        self.error_label.setText(message)
        self.error_banner.show()

    @Slot()
    def hide_error(self) -> None:
        """Hide the inline error banner."""
        self.error_banner.hide()
        self.error_label.clear()

    @Slot()
    def on_new_chat_clicked(self) -> None:
        """Create and select a fresh conversation."""
        if self._is_streaming:
            return
        self.hide_error()
        try:
            conv = self._controller.create_conversation("New Chat")
            if self.conversation_search_input.text().strip():
                self.conversation_search_input.blockSignals(True)
                self.conversation_search_input.clear()
                self.conversation_search_input.blockSignals(False)
            conversations = self._controller.list_conversations()
            self._populate_conversation_list(conversations, select_id=conv.id)
        except NexaError as exc:
            self.show_error(str(exc))

    @Slot(str)
    def _on_conversation_search_changed(self, query_text: str) -> None:
        if self._is_streaming:
            return
        self.hide_error()
        try:
            matches = self._controller.search_conversations(query_text)
        except NexaError as exc:
            self.show_error(str(exc))
            return

        self.conversation_list.blockSignals(True)
        self.conversation_list.clear()
        selected_row = -1
        for index, conv in enumerate(matches):
            item = QListWidgetItem(conv.title)
            item.setData(Qt.ItemDataRole.UserRole, conv.id)
            self.conversation_list.addItem(item)
            if conv.id == self._current_conversation_id:
                selected_row = index
        if selected_row >= 0:
            self.conversation_list.setCurrentRow(selected_row)
        self.conversation_list.blockSignals(False)

    @Slot()
    def on_rename_chat_clicked(self) -> None:
        """Rename the active conversation after sanitizing and bounding title length."""
        if self._is_streaming or self._current_conversation_id is None:
            return
        self.hide_error()
        current_title = self.chat_title_label.text()
        if self._rename_callback is not None:
            new_title = self._rename_callback(current_title)
        else:
            text, accepted = QInputDialog.getText(
                self,
                "Rename Conversation",
                "Enter a conversation title (max 120 characters):",
                text=current_title,
            )
            new_title = text if accepted else None
        if new_title is None:
            return
        try:
            updated = self._controller.rename_conversation(self._current_conversation_id, new_title)
        except NexaError as exc:
            self.show_error(str(exc))
            return
        self._sync_sidebar_title(updated)

    @Slot()
    def on_export_chat_clicked(self) -> None:
        """Validate, confirm (Level 2), and export active conversation to .md or .txt."""
        if self._is_streaming or (self._coordinator is not None and self._coordinator.is_busy):
            return
        if self._current_conversation_id is None:
            return
        self.hide_error()
        conv_id = self._current_conversation_id

        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", self.chat_title_label.text()).strip("_") or "chat"
        default_dir = Path.home() / "Documents"
        if not default_dir.exists():
            default_dir = Path.home()
        default_file = str((default_dir / f"{slug[:48]}.md").resolve())

        if self._export_path_callback is not None:
            chosen_path = self._export_path_callback(default_file)
        else:
            selected_path, _selected_filter = QFileDialog.getSaveFileName(
                self,
                "Export Conversation (.md or .txt)",
                default_file,
                "Markdown (*.md);;Plain Text (*.txt)",
                options=QFileDialog.Option.DontConfirmOverwrite,
            )
            chosen_path = selected_path or None
        if not chosen_path:
            return

        route_result = self._controller.validate_automation_action(
            "export_chat",
            {"path": chosen_path, "conversation_id": conv_id},
            source="ui",
        )
        if route_result.kind.value != "action" or route_result.request is None:
            self.show_error(
                route_result.error or route_result.message or "Export destination rejected."
            )
            return

        if self._coordinator is not None and not self._coordinator.begin_stream(conv_id):
            self.show_error("NEXA is currently busy.")
            return

        cancel_event = threading.Event()
        self._cancel_event = cancel_event
        self._set_streaming_ui(True)
        self._turn_helper.start_validated_action(
            conv_id,
            route_result,
            cancel_event=cancel_event,
        )

    @Slot()
    def on_delete_chat_clicked(self) -> None:
        """Delete the currently selected conversation."""
        if self._is_streaming or self._current_conversation_id is None:
            return
        self.hide_error()
        try:
            self._controller.delete_conversation(self._current_conversation_id)
            conversations = self._controller.list_conversations()
            if not conversations:
                created = self._controller.create_conversation("New Chat")
                conversations = [created]
            self._populate_conversation_list(conversations, select_id=conversations[0].id)
        except NexaError as exc:
            self.show_error(str(exc))

    @Slot(QListWidgetItem, QListWidgetItem)
    def _on_conversation_selected(
        self,
        current: QListWidgetItem | None,
        _previous: QListWidgetItem | None,
    ) -> None:
        if current is None or self._is_streaming:
            return
        conv_id = int(current.data(Qt.ItemDataRole.UserRole))
        self._load_conversation(conv_id)

    @Slot()
    def on_send_or_stop_clicked(self) -> None:
        """Dispatch either Send or Stop depending on active streaming state."""
        if self._is_streaming:
            self.cancel_active_stream()
        else:
            self.on_send_clicked()

    @Slot()
    def on_send_clicked(self) -> None:
        """Persist user message and start QThread streaming response."""
        if self._is_streaming or (self._coordinator is not None and self._coordinator.is_busy):
            return
        prompt_text = self.input_edit.toPlainText().strip()
        if not prompt_text:
            self.show_error("Please enter a message before sending.")
            return

        self.hide_error()
        target_id = self._current_conversation_id or 0
        try:
            conversation, _saved = self._controller.save_user_message(target_id, prompt_text)
        except NexaError as exc:
            self.show_error(str(exc))
            return

        if self._coordinator is not None and not self._coordinator.begin_stream(conversation.id):
            self.show_error("NEXA is currently answering in Quick Chat.")
            return

        source = self._pending_input_source
        self._pending_input_source = "text"
        self._current_conversation_id = conversation.id
        self._sync_sidebar_title(conversation)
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
        if self._coordinator is not None:
            self._suppress_self_sync = True
            try:
                if is_error:
                    self._coordinator.end_stream_error(conversation_id)
                else:
                    self._coordinator.end_stream_success(conversation_id)
            finally:
                self._suppress_self_sync = False
        if is_error:
            self.show_error(message_text)
        self.input_edit.setFocus()

    @Slot(int)
    def _on_automation_cancelled(self, conversation_id: int) -> None:
        self.transcript.discard_empty_stream()
        self._set_streaming_ui(False)
        self._cancel_event = None
        if self._coordinator is not None:
            self._suppress_self_sync = True
            try:
                self._coordinator.end_stream_cancelled(conversation_id)
            finally:
                self._suppress_self_sync = False
        self.input_edit.setFocus()

    def _sync_sidebar_title(self, conversation: ConversationRecord) -> None:
        self.chat_title_label.setText(conversation.title)
        current_item = self.conversation_list.currentItem()
        if (
            current_item is not None
            and int(current_item.data(Qt.ItemDataRole.UserRole)) == conversation.id
        ):
            current_item.setText(conversation.title)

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
        self._is_streaming = active
        self.new_chat_button.setEnabled(not active)
        self.conversation_search_input.setEnabled(not active)
        self.rename_chat_button.setEnabled(not active)
        self.export_chat_button.setEnabled(not active)
        self.delete_chat_button.setEnabled(not active)
        self.conversation_list.setEnabled(not active)
        self.input_edit.setEnabled(not active)
        if self._voice_bridge is not None:
            self.mic_button.setEnabled(not active)
        self.send_button.setText("Stop" if active else "Send")
        if active:
            self.loading_label.setText(
                f"Generating response with {self._controller.active_model}..."
            )
            self.loading_label.show()
            self.loading_bar.show()
        else:
            self.loading_label.hide()
            self.loading_bar.hide()

    @Slot(str)
    def _on_stream_chunk(self, token: str) -> None:
        if self._coordinator is not None:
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
        if self._coordinator is not None:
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
        if self._coordinator is not None:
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
        if self._coordinator is not None:
            self._suppress_self_sync = True
            try:
                self._coordinator.end_stream_error(conversation_id)
            finally:
                self._suppress_self_sync = False
        self.show_error(error_message)
        self.input_edit.setFocus()

    @Slot(object)
    def _on_reminder_triggered(self, payload: object) -> None:
        title = getattr(payload, "tray_title", "NEXA Reminder")
        body = getattr(payload, "tray_body", "")
        self.show_reminder_notification(str(title), str(body))
        if self.reminders_panel is not None:
            self.reminders_panel.refresh()

    @Slot(str, str)
    def show_reminder_notification(self, title: str, body: str = "") -> None:
        """Display an in-app dismissible banner for a triggered reminder."""
        text = f"{title} — {body}" if body and body != title else title
        self.reminder_label.setText(text)
        self.reminder_banner.show()

    @Slot()
    def hide_reminder_notification(self) -> None:
        """Hide the active reminder banner."""
        self.reminder_banner.hide()
        self.reminder_label.clear()

    @Slot()
    def _clear_chat_thread(self, finished_thread: QThread | None = None) -> None:
        if finished_thread is None or self._chat_thread is finished_thread:
            self._chat_thread = None
            self._chat_worker = None
            self._cancel_event = None

    def cancel_active_stream(self) -> None:
        """Signal the active streaming worker to stop cleanly."""
        if self._cancel_event is not None:
            self._cancel_event.set()
            self.loading_label.setText("Stopping response...")
        if self._voice_bridge is not None:
            self._voice_bridge.stop_speaking()

    def prepare_for_quit(self) -> None:
        """Force quit mode and safely terminate all background worker threads."""
        self._force_quit = True
        self.cancel_active_stream()
        self._turn_helper.shutdown()
        if self.documents_panel is not None:
            self.documents_panel.shutdown()
        if self.activity_panel is not None:
            self.activity_panel.shutdown()
        if self._voice_bridge is not None:
            self._voice_bridge.shutdown()
        for thread in (self._chat_thread, self._health_thread):
            if thread is not None:
                try:
                    if thread.isRunning():
                        thread.quit()
                        thread.wait(3000)
                except RuntimeError:
                    pass

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        """Minimize to system tray when enabled, or shut down workers cleanly."""
        if self._minimize_to_tray and not self._force_quit:
            event.ignore()
            self.hide()
            return
        self.prepare_for_quit()
        super().closeEvent(event)
