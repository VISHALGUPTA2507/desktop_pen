"""Provider-independent AI interfaces and normalized data models."""

from __future__ import annotations

import threading
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

ChatRole = Literal["system", "user", "assistant"]


@dataclass(frozen=True, slots=True)
class ChatMessage:
    """Normalized chat message independent of any specific LLM backend."""

    role: ChatRole
    content: str


@dataclass(frozen=True, slots=True)
class AIRequestOptions:
    """Inference options passed to an AI provider."""

    model: str
    num_ctx: int = 2048
    temperature: float = 0.4


@dataclass(frozen=True, slots=True)
class AIStreamChunk:
    """Single streamed token delta or terminal marker from an AI provider."""

    content: str
    done: bool = False
    model: str | None = None


@dataclass(frozen=True, slots=True)
class AIHealthStatus:
    """Health and readiness status for a local AI provider."""

    available: bool
    provider_name: str
    model: str
    model_ready: bool
    message: str
    version: str | None = None
    available_models: tuple[str, ...] = ()


@runtime_checkable
class AIProvider(Protocol):
    """Protocol implemented by all swappable local AI backends."""

    @property
    def provider_name(self) -> str:
        """Return the unique identifier for this provider."""
        ...

    def health_check(self, model: str) -> AIHealthStatus:
        """Check whether the runtime is reachable and the target model exists."""
        ...

    def list_models(self) -> list[str]:
        """Return available local model names."""
        ...

    def chat_stream(
        self,
        messages: Sequence[ChatMessage],
        options: AIRequestOptions,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[AIStreamChunk]:
        """Yield streamed token chunks for the given message sequence."""
        ...

    def chat(
        self,
        messages: Sequence[ChatMessage],
        options: AIRequestOptions,
        cancel_event: threading.Event | None = None,
    ) -> str:
        """Collect and return a complete chat response."""
        ...
