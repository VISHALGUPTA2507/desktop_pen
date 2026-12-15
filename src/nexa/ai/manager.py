"""Provider manager enabling swappable local AI backends."""

from __future__ import annotations

import threading
from collections.abc import Iterator, Sequence

from nexa.ai.base import (
    AIHealthStatus,
    AIProvider,
    AIRequestOptions,
    AIStreamChunk,
    ChatMessage,
)
from nexa.core.exceptions import ProviderUnavailableError


class ProviderManager:
    """Registry and active selector for local AI providers."""

    def __init__(self, default_provider: str = "ollama") -> None:
        self._providers: dict[str, AIProvider] = {}
        self._active_name = default_provider

    def register(self, provider: AIProvider, *, set_active: bool = False) -> None:
        """Register an AI provider instance by its provider_name."""
        self._providers[provider.provider_name] = provider
        if set_active or len(self._providers) == 1:
            self._active_name = provider.provider_name

    def set_active(self, provider_name: str) -> None:
        """Switch the active local provider by name."""
        if provider_name not in self._providers:
            raise ProviderUnavailableError(f"Provider '{provider_name}' is not registered.")
        self._active_name = provider_name

    @property
    def active_provider(self) -> AIProvider:
        """Return the currently active AIProvider."""
        provider = self._providers.get(self._active_name)
        if provider is None:
            raise ProviderUnavailableError(
                f"Active AI provider '{self._active_name}' is not configured."
            )
        return provider

    def list_providers(self) -> list[str]:
        """Return registered provider names."""
        return list(self._providers.keys())

    def health_check(self, model: str) -> AIHealthStatus:
        """Delegate health check to the active provider."""
        return self.active_provider.health_check(model)

    def chat_stream(
        self,
        messages: Sequence[ChatMessage],
        options: AIRequestOptions,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[AIStreamChunk]:
        """Delegate streaming chat to the active provider."""
        return self.active_provider.chat_stream(messages, options, cancel_event)
