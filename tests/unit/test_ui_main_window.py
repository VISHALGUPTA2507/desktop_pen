"""Headless PySide6 UI tests using pytest-qt."""

from __future__ import annotations

from pytestqt.qtbot import QtBot

from nexa.ai.context_builder import ContextBuilder
from nexa.ai.manager import ProviderManager
from nexa.core.chat_controller import ChatController
from nexa.core.config import AIConfig
from nexa.core.exceptions import ProviderUnavailableError
from nexa.storage.repositories import ConversationRepository
from nexa.ui.main_window import MainWindow
from tests.conftest import FakeAIProvider


def test_main_window_sends_message_and_streams_reply(
    qtbot: QtBot,
    chat_controller: ChatController,
) -> None:
    window = MainWindow(chat_controller, auto_check_health=True)
    qtbot.addWidget(window)
    window.show()

    qtbot.waitUntil(lambda: "Ready" in window.status_pill.text(), timeout=2000)

    window.input_edit.setPlainText("Hi NEXA")
    window.send_button.click()

    qtbot.waitUntil(
        lambda: not window._is_streaming and window.transcript.bubble_count == 2,
        timeout=3000,
    )
    assert window.send_button.text() == "Send"
    assert window.error_banner.isHidden()
    assert window.chat_title_label.text() == "Hi NEXA"

    window.close()


def test_main_window_shows_error_banner_when_provider_fails(
    qtbot: QtBot,
    repository: ConversationRepository,
) -> None:
    failing_provider = FakeAIProvider(
        available=False,
        raise_on_stream=ProviderUnavailableError("Ollama is offline at http://127.0.0.1:11434."),
    )
    manager = ProviderManager(default_provider="fake")
    manager.register(failing_provider, set_active=True)
    controller = ChatController(
        provider_manager=manager,
        repository=repository,
        context_builder=ContextBuilder(),
        ai_config=AIConfig(provider_name="fake"),
    )

    window = MainWindow(controller, auto_check_health=True)
    qtbot.addWidget(window)
    window.show()

    qtbot.waitUntil(lambda: window.status_pill.text() == "Ollama Offline", timeout=2000)
    assert not window.error_banner.isHidden()

    window.hide_error()
    window.input_edit.setPlainText("Test offline")
    window.send_button.click()

    qtbot.waitUntil(
        lambda: not window._is_streaming and not window.error_banner.isHidden(),
        timeout=3000,
    )
    assert "offline" in window.error_label.text().lower()
    assert window.transcript.bubble_count == 1  # user message preserved, empty assistant discarded

    window.close()


def test_main_window_new_chat_and_cancel_stream(
    qtbot: QtBot,
    repository: ConversationRepository,
) -> None:
    slow_provider = FakeAIProvider(
        chunks=("One ", "Two ", "Three"),
        delay_seconds=0.15,
    )
    manager = ProviderManager(default_provider="fake")
    manager.register(slow_provider, set_active=True)
    controller = ChatController(
        provider_manager=manager,
        repository=repository,
        context_builder=ContextBuilder(),
        ai_config=AIConfig(provider_name="fake"),
    )

    window = MainWindow(controller, auto_check_health=False)
    qtbot.addWidget(window)
    window.show()

    window.input_edit.setPlainText("Slow test")
    window.send_button.click()
    assert window._is_streaming is True
    assert window.send_button.text() == "Stop"

    window.send_button.click()  # cancel stream
    qtbot.waitUntil(lambda: not window._is_streaming, timeout=3000)
    assert window.send_button.text() == "Send"

    window.on_new_chat_clicked()
    assert window.conversation_list.count() == 2
    assert window.transcript.bubble_count == 0

    window.close()
