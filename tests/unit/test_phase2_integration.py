"""Integration unit tests for Phase 2 desktop session, tray, and chat sync."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

from nexa.ai.context_builder import ContextBuilder
from nexa.ai.manager import ProviderManager
from nexa.core.chat_controller import ChatController
from nexa.core.config import AIConfig, AppConfig
from nexa.storage.db import DatabaseManager
from nexa.storage.repositories import ConversationRepository
from nexa.ui.companion.settings import CompanionSettings
from tests.conftest import FakeAIProvider


def test_desktop_session_syncs_quick_chat_with_main_window_and_shuts_down(
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    from nexa.app import DesktopApplicationSession

    app = QApplication.instance()
    assert isinstance(app, QApplication)

    config = AppConfig(data_dir=tmp_path, ai=AIConfig(provider_name="fake"))
    db_manager = DatabaseManager(config.storage.db_path)
    db_manager.initialize()
    repo = ConversationRepository(db_manager)

    provider = FakeAIProvider(chunks=("Hi ", "Vishal!"))
    manager = ProviderManager(default_provider="fake")
    manager.register(provider, set_active=True)
    controller = ChatController(
        provider_manager=manager,
        repository=repo,
        context_builder=ContextBuilder(),
        ai_config=config.ai,
    )

    session = DesktopApplicationSession(
        app=app,
        config=config,
        controller=controller,
        db_manager=db_manager,
        instance_guard=None,
        auto_check_health=True,
    )
    session.start()

    try:
        qtbot.waitUntil(lambda: "Ready" in session.main_window.status_pill.text(), timeout=2000)

        # Open Quick Chat from companion and send a message
        session.open_quick_chat()
        assert session.quick_chat.isVisible()
        session.quick_chat.input_edit.setPlainText("Sync check")
        session.quick_chat.send_button.click()

        qtbot.waitUntil(
            lambda: (
                not session.coordinator.is_busy and session.quick_chat.transcript.bubble_count == 2
            ),
            timeout=3000,
        )
        # MainWindow transcript should automatically sync from SQLite via coordinator!
        assert session.main_window.transcript.bubble_count == 2

        # Hide and show companion
        session.hide_companion()
        assert not session.companion.isVisible()
        assert not session.quick_chat.isVisible()
        session.show_companion()
        assert session.companion.isVisible()

        # Apply updated settings
        session.apply_companion_settings(
            CompanionSettings(
                character_size=120,
                animations_enabled=False,
                always_on_top=False,
                minimize_to_tray=False,
                companion_visible=True,
            )
        )
        assert session.companion.width() == 120
        assert session.state_machine.animations_enabled is False

        # Close main window when minimize_to_tray=True hides it rather than quitting
        session.main_window.set_minimize_to_tray(True)
        session.main_window.close()
        assert not session.main_window.isVisible()
        session.open_full_chat()
        assert session.main_window.isVisible()
    finally:
        session.shutdown()
        app.setQuitOnLastWindowClosed(True)
