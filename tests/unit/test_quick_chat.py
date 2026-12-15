"""Unit tests for CompanionCoordinator and QuickChatPopup."""

from __future__ import annotations

from PySide6.QtCore import QRect
from pytestqt.qtbot import QtBot

from nexa.ai.base import AIHealthStatus
from nexa.ai.context_builder import ContextBuilder
from nexa.ai.manager import ProviderManager
from nexa.core.chat_controller import ChatController
from nexa.core.config import AIConfig
from nexa.core.exceptions import ProviderUnavailableError
from nexa.storage.repositories import ConversationRepository
from nexa.ui.companion.coordinator import CompanionCoordinator
from nexa.ui.companion.quick_chat_popup import QuickChatPopup
from nexa.ui.companion.state_machine import CompanionState, MascotStateMachine
from tests.conftest import FakeAIProvider


def test_coordinator_drives_mascot_states_and_busy_lock(qtbot: QtBot) -> None:
    machine = MascotStateMachine(happy_duration_ms=80)
    coord = CompanionCoordinator(machine)

    assert coord.begin_stream(1) is True
    assert coord.is_busy is True
    assert machine.state == CompanionState.THINKING

    # Second simultaneous stream must be rejected.
    assert coord.begin_stream(2) is False

    coord.notify_stream_token()
    assert machine.state == CompanionState.SPEAKING

    coord.end_stream_success(1)
    assert coord.is_busy is False
    assert machine.state == CompanionState.HAPPY

    qtbot.waitUntil(lambda: machine.state == CompanionState.IDLE, timeout=1000)

    coord.notify_health(
        AIHealthStatus(
            available=False,
            provider_name="fake",
            model="qwen2.5:1.5b",
            model_ready=False,
            message="Offline",
        )
    )
    assert machine.state == CompanionState.ERROR


def test_quick_chat_popup_streams_and_persists_to_sqlite(
    qtbot: QtBot,
    chat_controller: ChatController,
) -> None:
    machine = MascotStateMachine(happy_duration_ms=200)
    coord = CompanionCoordinator(machine)
    popup = QuickChatPopup(chat_controller, coord)
    qtbot.addWidget(popup)

    popup.show_near_anchor(QRect(500, 500, 96, 96))
    assert popup.isVisible()

    popup.input_edit.setPlainText("Quick hello")
    popup.send_button.click()

    qtbot.waitUntil(
        lambda: not coord.is_busy and popup.transcript.bubble_count == 2,
        timeout=3000,
    )
    assert machine.state == CompanionState.HAPPY
    conv_id = coord.active_conversation_id
    assert conv_id is not None
    saved = chat_controller.get_messages(conv_id)
    assert [(m.role, m.content) for m in saved] == [
        ("user", "Quick hello"),
        ("assistant", "Hello from NEXA!"),
    ]
    popup.close()


def test_quick_chat_popup_sets_error_state_on_failure(
    qtbot: QtBot,
    repository: ConversationRepository,
) -> None:
    failing = FakeAIProvider(
        available=False,
        raise_on_stream=ProviderUnavailableError("Ollama offline"),
    )
    manager = ProviderManager(default_provider="fake")
    manager.register(failing, set_active=True)
    controller = ChatController(
        provider_manager=manager,
        repository=repository,
        context_builder=ContextBuilder(),
        ai_config=AIConfig(provider_name="fake"),
    )
    machine = MascotStateMachine()
    coord = CompanionCoordinator(machine)
    popup = QuickChatPopup(controller, coord)
    qtbot.addWidget(popup)

    popup.show_near_anchor(QRect(400, 400, 96, 96))
    popup.input_edit.setPlainText("Test error")
    popup.send_button.click()

    qtbot.waitUntil(
        lambda: not coord.is_busy and not popup.error_banner.isHidden(),
        timeout=3000,
    )
    assert machine.state == CompanionState.ERROR
    assert "offline" in popup.error_label.text().lower()
    popup.close()
