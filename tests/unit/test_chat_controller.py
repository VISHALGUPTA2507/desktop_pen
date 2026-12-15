"""Unit tests for ChatController and bounded ContextBuilder."""

from __future__ import annotations

import threading

import pytest

from nexa.ai.context_builder import ContextBuilder
from nexa.core.chat_controller import ChatController
from nexa.core.exceptions import ValidationError
from tests.conftest import FakeAIProvider


def test_context_builder_enforces_message_and_char_budgets() -> None:
    builder = ContextBuilder(
        system_prompt="System.",
        max_history_messages=4,
        max_context_chars=45,
    )
    history = [
        ("user", "old message that should be dropped"),
        ("assistant", "old reply dropped"),
        ("user", "recent question"),
        ("assistant", "recent answer"),
    ]
    built = builder.build(history)
    assert built[0].role == "system"
    contents = [m.content for m in built]
    assert "old message that should be dropped" not in contents
    assert "old reply dropped" not in contents
    assert "recent answer" in contents


def test_controller_persists_user_and_assistant_messages(
    chat_controller: ChatController,
    fake_provider: FakeAIProvider,
) -> None:
    conv = chat_controller.create_conversation("New Chat")
    updated_conv, user_msg = chat_controller.save_user_message(conv.id, "Explain WAL mode briefly")
    assert user_msg.role == "user"
    assert updated_conv.title == "Explain WAL mode briefly"

    streamed: list[str] = []
    assistant_msg = chat_controller.generate_assistant_reply(conv.id, streamed.append)
    assert assistant_msg is not None
    assert assistant_msg.content == "Hello from NEXA!"
    assert "".join(streamed) == "Hello from NEXA!"
    assert len(fake_provider.received_messages) == 1

    persisted = chat_controller.get_messages(conv.id)
    assert [m.role for m in persisted] == ["user", "assistant"]


def test_controller_rejects_blank_message(chat_controller: ChatController) -> None:
    conv = chat_controller.create_conversation("New Chat")
    with pytest.raises(ValidationError):
        chat_controller.save_user_message(conv.id, "   ")


def test_controller_handles_immediate_cancellation(
    chat_controller: ChatController,
) -> None:
    conv = chat_controller.create_conversation("Cancel Test")
    chat_controller.save_user_message(conv.id, "Hello")
    cancel_event = threading.Event()
    cancel_event.set()

    result = chat_controller.generate_assistant_reply(conv.id, lambda _t: None, cancel_event)
    assert result is None
    assert [m.role for m in chat_controller.get_messages(conv.id)] == ["user"]
