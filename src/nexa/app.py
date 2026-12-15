"""Application composition root for NEXA desktop, companion, and voice."""

from __future__ import annotations

import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from PySide6.QtCore import QObject, QTimer, Slot
from PySide6.QtWidgets import QApplication

from nexa.ai.context_builder import ContextBuilder
from nexa.ai.manager import ProviderManager
from nexa.ai.ollama_provider import OllamaProvider
from nexa.automation.coordinator import AutomationCoordinator
from nexa.automation.intent_router import IntentRouter
from nexa.core.chat_controller import ChatController
from nexa.core.config import AppConfig
from nexa.core.exceptions import NexaError, VoiceError
from nexa.core.logging_setup import configure_logging
from nexa.memory.service import MemoryService
from nexa.reminders.scheduler import ReminderScheduler
from nexa.reminders.service import ReminderService
from nexa.security.owner_auth import OwnerAuthManager
from nexa.security.permissions import PermissionGate
from nexa.storage.db import DatabaseManager
from nexa.storage.repositories import (
    AuditLogRepository,
    ConversationRepository,
    MemoryRepository,
    ReminderRepository,
    TaskRepository,
)
from nexa.tasks.service import TaskService
from nexa.ui.automation_turn import ScreenshotCaptureBridge
from nexa.ui.companion.companion_window import CompanionWindow
from nexa.ui.companion.coordinator import CompanionCoordinator
from nexa.ui.companion.quick_chat_popup import QuickChatPopup
from nexa.ui.companion.settings import CompanionSettings, CompanionSettingsStore
from nexa.ui.companion.settings_dialog import CompanionSettingsDialog
from nexa.ui.companion.single_instance import SingleInstanceGuard
from nexa.ui.companion.state_machine import MascotStateMachine
from nexa.ui.companion.tray import TrayManager, create_nexa_tray_icon
from nexa.ui.main_window import MainWindow
from nexa.voice.manager import VoiceManager

logger = logging.getLogger(__name__)


def load_stylesheet() -> str:
    """Load the Qt stylesheet from package resources."""
    qss_path = Path(__file__).resolve().parent / "ui" / "styles.qss"
    if not qss_path.exists():
        return ""
    return qss_path.read_text(encoding="utf-8")


def build_controller(config: AppConfig) -> tuple[ChatController, DatabaseManager]:
    """Build wired storage, AI provider, and controller instances."""
    db_manager = DatabaseManager(config.storage.db_path)
    db_manager.initialize()
    repository = ConversationRepository(db_manager)
    audit_repository = AuditLogRepository(db_manager)
    memory_repository = MemoryRepository(db_manager)
    task_repository = TaskRepository(db_manager)
    reminder_repository = ReminderRepository(db_manager)

    provider_manager = ProviderManager(default_provider=config.ai.provider_name)
    ollama = OllamaProvider(
        base_url=config.ai.base_url,
        timeout_seconds=config.ai.timeout_seconds,
    )
    provider_manager.register(ollama, set_active=True)

    context_builder = ContextBuilder(
        max_history_messages=config.ai.max_history_messages,
        max_context_chars=config.ai.max_context_chars,
    )
    permission_gate = PermissionGate(allow_system_actions=False)
    owner_auth = OwnerAuthManager(db_manager)
    memory_service = MemoryService(memory_repository, permission_gate=permission_gate)
    task_service = TaskService(task_repository, permission_gate=permission_gate)
    reminder_service = ReminderService(
        reminder_repository,
        task_repository=task_repository,
        permission_gate=permission_gate,
    )
    intent_router = IntentRouter(
        provider_manager=provider_manager,
        ai_config=config.ai,
        automation_config=config.automation,
        permission_gate=permission_gate,
    )
    automation_coordinator = AutomationCoordinator(
        automation_config=config.automation,
        permission_gate=permission_gate,
        audit_repository=audit_repository,
        provider_manager=provider_manager,
        ai_config=config.ai,
        memory_service=memory_service,
        task_service=task_service,
        reminder_service=reminder_service,
        conversation_repository=repository,
        owner_auth=owner_auth,
    )
    controller = ChatController(
        provider_manager=provider_manager,
        repository=repository,
        context_builder=context_builder,
        ai_config=config.ai,
        intent_router=intent_router,
        automation_coordinator=automation_coordinator,
        memory_service=memory_service,
        owner_auth=owner_auth,
    )
    return controller, db_manager


class DesktopApplicationSession(QObject):
    """Owns and coordinates Phase 1 MainWindow, Phase 2 Companion, and Phase 3 Voice."""

    def __init__(
        self,
        app: QApplication,
        config: AppConfig,
        controller: ChatController,
        db_manager: DatabaseManager,
        instance_guard: SingleInstanceGuard | None = None,
        *,
        voice_manager: VoiceManager | None = None,
        reminder_scheduler: ReminderScheduler | None = None,
        auto_check_health: bool = True,
        start_reminder_scheduler: bool = True,
    ) -> None:
        super().__init__()
        self._app = app
        self._config = config
        self._controller = controller
        self._db_manager = db_manager
        self._instance_guard = instance_guard
        self._shut_down = False
        self._start_reminder_scheduler = start_reminder_scheduler

        self.settings_store = CompanionSettingsStore(config.data_dir / "companion.ini")
        self.settings = self.settings_store.load()
        if self.settings.ai_model and self.settings.ai_model != controller.active_model:
            try:
                controller.set_active_model(self.settings.ai_model, require_installed=False)
            except NexaError:
                logger.warning("Ignoring invalid persisted AI model; keeping configured default.")

        self.voice_manager = voice_manager or VoiceManager(config.voice)
        self._apply_voice_preferences(self.settings)

        self.state_machine = MascotStateMachine()
        self.coordinator = CompanionCoordinator(self.state_machine)
        self._screenshot_bridge = ScreenshotCaptureBridge(self)
        if controller.automation_coordinator is not None:
            controller.automation_coordinator.system_service.set_screenshot_saver(
                self._screenshot_bridge.capture_to_file
            )
        self.tray = TrayManager(companion_visible=self.settings.companion_visible)
        self.companion = CompanionWindow(self.state_machine, self.settings)
        self.quick_chat = QuickChatPopup(
            controller=controller,
            coordinator=self.coordinator,
            voice_manager=self.voice_manager,
            always_on_top=self.settings.always_on_top,
        )
        auto_coord = controller.automation_coordinator
        task_repo = TaskRepository(db_manager)
        reminder_repo = ReminderRepository(db_manager)
        perm_gate = PermissionGate(allow_system_actions=False)
        self.task_service = (
            auto_coord.task_service
            if auto_coord is not None and auto_coord.task_service is not None
            else TaskService(task_repo, permission_gate=perm_gate)
        )
        self.reminder_service = (
            auto_coord.reminder_service
            if auto_coord is not None and auto_coord.reminder_service is not None
            else ReminderService(
                reminder_repo, task_repository=task_repo, permission_gate=perm_gate
            )
        )

        self.main_window = MainWindow(
            controller=controller,
            coordinator=self.coordinator,
            voice_manager=self.voice_manager,
            memory_service=controller.memory_service,
            task_service=self.task_service,
            reminder_service=self.reminder_service,
            minimize_to_tray=(self.settings.minimize_to_tray and self.tray.is_available),
            auto_check_health=auto_check_health,
        )

        self.reminder_scheduler = reminder_scheduler or ReminderScheduler(
            self.reminder_service,
            tray=self.tray,
            coordinator=self.coordinator,
            voice_manager=self.voice_manager,
            is_busy_callback=self._is_voice_or_chat_busy,
            parent=self,
        )

        self._idle_unload_timer = QTimer(self)
        self._idle_unload_timer.setInterval(60_000)
        self._idle_unload_timer.timeout.connect(self.voice_manager.unload_idle_models)

        self._wire_signals()

    def _wire_signals(self) -> None:
        if self._instance_guard is not None:
            self._instance_guard.activation_requested.connect(self.open_full_chat)

        self.companion.quick_chat_requested.connect(self.open_quick_chat)
        self.companion.full_chat_requested.connect(self.open_full_chat)
        self.companion.settings_requested.connect(self.open_settings)
        self.companion.hide_requested.connect(self.hide_companion)
        self.companion.exit_requested.connect(self.quit_application)
        self.companion.position_committed.connect(self._on_position_committed)

        self.tray.open_quick_chat_requested.connect(self.open_quick_chat)
        self.tray.open_full_chat_requested.connect(self.open_full_chat)
        self.tray.toggle_companion_requested.connect(self.toggle_companion)
        self.tray.settings_requested.connect(self.open_settings)
        self.tray.quit_requested.connect(self.quit_application)

        self.coordinator.open_quick_chat_requested.connect(self.open_quick_chat)
        self.coordinator.open_full_chat_requested.connect(self.open_full_chat)
        self.coordinator.toggle_companion_requested.connect(self.toggle_companion)
        self.coordinator.settings_requested.connect(self.open_settings)
        self.coordinator.quit_requested.connect(self.quit_application)
        self.coordinator.mute_changed.connect(self._on_mute_changed)
        self.coordinator.health_updated.connect(self._on_health_updated)

    def start(self) -> None:
        """Show initial windows according to persisted settings."""
        if self.tray.is_available and self.settings.minimize_to_tray:
            self._app.setQuitOnLastWindowClosed(False)
        else:
            self._app.setQuitOnLastWindowClosed(True)

        self.main_window.show()
        if self.settings.companion_visible:
            self.companion.show()
        self._idle_unload_timer.start()
        if self._start_reminder_scheduler:
            self.reminder_scheduler.start(check_immediately=True)

    @Slot()
    def open_quick_chat(self) -> None:
        """Show the floating companion if hidden and toggle Quick Chat beside it."""
        if not self.companion.isVisible():
            self.show_companion()
        if self.quick_chat.isVisible():
            self.quick_chat.hide()
            return
        self.quick_chat.show_near_anchor(self.companion.geometry())

    @Slot()
    def open_full_chat(self) -> None:
        """Restore and focus the full chat window."""
        self.main_window.showNormal()
        self.main_window.raise_()
        self.main_window.activateWindow()

    @Slot()
    def show_companion(self) -> None:
        """Show the floating companion and persist visibility."""
        self.companion.show()
        self.tray.set_companion_visible(True)
        self._save_settings(self._copy_settings(companion_visible=True))

    @Slot()
    def hide_companion(self) -> None:
        """Hide the floating companion and Quick Chat popup."""
        self.quick_chat.hide()
        self.companion.hide()
        self.tray.set_companion_visible(False)
        self._save_settings(self._copy_settings(companion_visible=False))

    @Slot()
    def toggle_companion(self) -> None:
        """Toggle companion visibility between shown and hidden."""
        if self.companion.isVisible():
            self.hide_companion()
        else:
            self.show_companion()

    @Slot()
    def open_settings(self) -> None:
        """Open the companion & voice customization dialog and apply saved changes."""
        try:
            devices = self.voice_manager.list_input_devices()
        except VoiceError:
            devices = []
        voices = self.voice_manager.list_tts_voices()

        dialog = CompanionSettingsDialog(
            self.settings,
            input_devices=devices,
            tts_voices=voices,
            active_model=self._controller.active_model,
            model_lister=self._controller.list_available_models,
            is_busy_callback=self._is_voice_or_chat_busy,
            voice_manager=self.voice_manager,
            owner_auth=self._controller.owner_auth,
            parent=self.main_window,
        )
        dialog.settings_applied.connect(self.apply_companion_settings)
        dialog.exec()

    @Slot(object)
    def apply_companion_settings(self, updated: CompanionSettings) -> None:
        """Persist and live-apply updated companion, voice, and local AI model settings."""
        resolved_model = self._controller.active_model
        target_model = updated.ai_model
        if target_model and target_model != resolved_model:
            if self._is_voice_or_chat_busy():
                self.main_window.show_error(
                    "Cannot switch local AI model while chat, automation, or voice is active."
                )
                updated = self._copy_settings(
                    updated,
                    ai_model=resolved_model,
                )
            else:
                try:
                    resolved_model = self._controller.set_active_model(
                        target_model, require_installed=True
                    )
                    self.coordinator.notify_model_changed(resolved_model)
                except NexaError as exc:
                    self.main_window.show_error(str(exc))
                    updated = self._copy_settings(updated, ai_model=resolved_model)
        elif target_model is None:
            updated = self._copy_settings(updated, ai_model=resolved_model)

        self._save_settings(updated)
        self.companion.apply_settings(updated)
        self.quick_chat.set_always_on_top(updated.always_on_top)
        tray_minimize = updated.minimize_to_tray and self.tray.is_available
        self.main_window.set_minimize_to_tray(tray_minimize)
        self._app.setQuitOnLastWindowClosed(not tray_minimize)
        self._apply_voice_preferences(updated)
        self.coordinator.notify_mute_changed(not updated.voice_response_enabled)

    @Slot(object)
    def _on_health_updated(self, status: object) -> None:
        """Validate persisted startup model off non-blocking health results."""
        available = bool(getattr(status, "available", False))
        model_ready = bool(getattr(status, "model_ready", True))
        if not available or model_ready or self._is_voice_or_chat_busy():
            return
        installed = tuple(getattr(status, "available_models", ()) or ())
        if installed:
            self.reconcile_startup_model(installed)

    def reconcile_startup_model(self, installed_models: Sequence[str]) -> bool:
        """Fall back safely when a persisted Ollama model is no longer installed."""
        current = self._controller.active_model
        installed = [m for m in installed_models if m]
        if current in installed or not installed:
            return False
        fallback = self._config.ai.model if self._config.ai.model in installed else installed[0]
        try:
            chosen = self._controller.set_active_model(
                fallback,
                available_models=installed,
                require_installed=True,
            )
        except NexaError:
            return False
        self._save_settings(self._copy_settings(ai_model=chosen))
        self.coordinator.notify_model_changed(chosen)
        self.main_window.show_error(
            f"Saved model '{current}' is unavailable in local Ollama; using '{chosen}'."
        )
        return True

    def _apply_voice_preferences(self, settings: CompanionSettings) -> None:
        self.voice_manager.apply_preferences(
            input_device_index=settings.input_device_index,
            stt_model=settings.stt_model,
            tts_voice=settings.tts_voice,
            speech_speed=settings.speech_speed,
            muted=not settings.voice_response_enabled,
        )

    @Slot(bool)
    def _on_mute_changed(self, muted: bool) -> None:
        self._save_settings(self._copy_settings(voice_response_enabled=not muted))

    @Slot(int, int)
    def _on_position_committed(self, pos_x: int, pos_y: int) -> None:
        self._save_settings(self._copy_settings(position_x=pos_x, position_y=pos_y))

    def _copy_settings(
        self,
        base: CompanionSettings | None = None,
        *,
        companion_visible: bool | None = None,
        position_x: int | None = None,
        position_y: int | None = None,
        voice_response_enabled: bool | None = None,
        ai_model: str | None = None,
    ) -> CompanionSettings:
        src = base or self.settings
        return CompanionSettings(
            character_size=src.character_size,
            animations_enabled=src.animations_enabled,
            always_on_top=src.always_on_top,
            minimize_to_tray=src.minimize_to_tray,
            companion_visible=(
                src.companion_visible if companion_visible is None else companion_visible
            ),
            position_x=src.position_x if position_x is None else position_x,
            position_y=src.position_y if position_y is None else position_y,
            voice_response_enabled=(
                src.voice_response_enabled
                if voice_response_enabled is None
                else voice_response_enabled
            ),
            stt_model=src.stt_model,
            tts_voice=src.tts_voice,
            speech_speed=src.speech_speed,
            input_device_index=src.input_device_index,
            ai_model=src.ai_model if ai_model is None else ai_model,
        )

    def _save_settings(self, updated: CompanionSettings) -> None:
        self.settings = updated
        self.settings_store.save(updated)

    @Slot()
    def quit_application(self) -> None:
        """Shut down all windows, threads, voice models, tray, and DB, then quit."""
        self.shutdown()
        self._app.quit()

    def _is_voice_or_chat_busy(self) -> bool:
        if self.coordinator.is_busy or self.voice_manager.is_recording:
            return True
        for win in (self.main_window, self.quick_chat):
            bridge = getattr(win, "_voice_bridge", None)
            if bridge is not None and (bridge.is_transcribing or bridge.is_speaking):
                return True
        return False

    def shutdown(self) -> None:
        """Clean up workers, reminders, voice hardware, tray icon, and DB once."""
        if self._shut_down:
            return
        self._shut_down = True
        self._idle_unload_timer.stop()
        self.reminder_scheduler.shutdown()
        self.state_machine.set_active(False)
        self.quick_chat.shutdown()
        self.quick_chat.close()
        self.companion.close()
        self.main_window.prepare_for_quit()
        self.main_window.close()
        self.voice_manager.shutdown()
        self.tray.close()
        if self._instance_guard is not None:
            self._instance_guard.close()
        self._db_manager.close()


def run_app(config: AppConfig | None = None) -> int:
    """Start the NEXA PySide6 desktop, companion, and local voice application."""
    resolved_config = config or AppConfig.from_env()
    configure_logging(resolved_config.logging)
    logger.info("Starting %s Phase 3 desktop companion", resolved_config.app_name)

    app = QApplication.instance() or QApplication(sys.argv)
    assert isinstance(app, QApplication)
    app.setApplicationName(resolved_config.app_name)
    app.setWindowIcon(create_nexa_tray_icon())

    instance_guard = SingleInstanceGuard()
    if not instance_guard.try_acquire():
        logger.info("Another NEXA instance is already running; activation requested.")
        return 0

    stylesheet = load_stylesheet()
    if stylesheet:
        app.setStyleSheet(stylesheet)

    controller, db_manager = build_controller(resolved_config)
    session = DesktopApplicationSession(
        app=app,
        config=resolved_config,
        controller=controller,
        db_manager=db_manager,
        instance_guard=instance_guard,
    )
    app.aboutToQuit.connect(session.shutdown)
    session.start()
    return app.exec()
