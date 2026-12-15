"""Shared pytest fixtures and offline fakes for NEXA tests."""

from __future__ import annotations

import threading
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest

from nexa.ai.base import (
    AIHealthStatus,
    AIRequestOptions,
    AIStreamChunk,
    ChatMessage,
)
from nexa.ai.context_builder import ContextBuilder
from nexa.ai.manager import ProviderManager
from nexa.core.chat_controller import ChatController
from nexa.core.config import AIConfig
from nexa.core.exceptions import ProviderUnavailableError
from nexa.storage.db import DatabaseManager
from nexa.storage.repositories import ConversationRepository


class FakeAIProvider:
    """Deterministic offline AIProvider double for controller and UI tests."""

    def __init__(
        self,
        chunks: Sequence[str] = ("Hello ", "from ", "NEXA!"),
        *,
        available: bool = True,
        model_ready: bool = True,
        raise_on_stream: Exception | None = None,
        delay_seconds: float = 0.0,
    ) -> None:
        self._chunks = list(chunks)
        self._available = available
        self._model_ready = model_ready
        self._raise_on_stream = raise_on_stream
        self._delay_seconds = delay_seconds
        self.received_messages: list[list[ChatMessage]] = []

    @property
    def provider_name(self) -> str:
        return "fake"

    def health_check(self, model: str) -> AIHealthStatus:
        if not self._available:
            return AIHealthStatus(
                available=False,
                provider_name=self.provider_name,
                model=model,
                model_ready=False,
                message="Fake Ollama offline.",
            )
        if not self._model_ready:
            return AIHealthStatus(
                available=True,
                provider_name=self.provider_name,
                model=model,
                model_ready=False,
                message=f"Model '{model}' missing.",
            )
        return AIHealthStatus(
            available=True,
            provider_name=self.provider_name,
            model=model,
            model_ready=True,
            message=f"Ollama Ready ({model})",
        )

    def list_models(self) -> list[str]:
        if not self._available:
            raise ProviderUnavailableError("Fake Ollama offline.")
        return ["qwen2.5:1.5b"]

    def chat_stream(
        self,
        messages: Sequence[ChatMessage],
        options: AIRequestOptions,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[AIStreamChunk]:
        self.received_messages.append(list(messages))
        if self._raise_on_stream is not None:
            raise self._raise_on_stream

        for index, text in enumerate(self._chunks):
            if cancel_event is not None and cancel_event.is_set():
                break
            if self._delay_seconds > 0 and cancel_event is not None:
                cancel_event.wait(self._delay_seconds)
                if cancel_event.is_set():
                    break
            is_last = index == len(self._chunks) - 1
            yield AIStreamChunk(content=text, done=is_last, model=options.model)

    def chat(
        self,
        messages: Sequence[ChatMessage],
        options: AIRequestOptions,
        cancel_event: threading.Event | None = None,
    ) -> str:
        return "".join(c.content for c in self.chat_stream(messages, options, cancel_event))


@pytest.fixture
def db_manager(tmp_path: Path) -> Iterator[DatabaseManager]:
    """Yield an initialized temporary SQLite DatabaseManager."""
    manager = DatabaseManager(tmp_path / "test_nexa.db")
    manager.initialize()
    yield manager
    manager.close()


@pytest.fixture
def repository(db_manager: DatabaseManager) -> ConversationRepository:
    """Return a ConversationRepository backed by a temporary SQLite DB."""
    return ConversationRepository(db_manager)


@pytest.fixture
def fake_provider() -> FakeAIProvider:
    """Return a default healthy FakeAIProvider."""
    return FakeAIProvider()


@pytest.fixture
def chat_controller(
    repository: ConversationRepository,
    fake_provider: FakeAIProvider,
) -> ChatController:
    """Return a wired ChatController using temporary SQLite and FakeAIProvider."""
    manager = ProviderManager(default_provider="fake")
    manager.register(fake_provider, set_active=True)
    return ChatController(
        provider_manager=manager,
        repository=repository,
        context_builder=ContextBuilder(max_history_messages=6, max_context_chars=1200),
        ai_config=AIConfig(provider_name="fake"),
    )
