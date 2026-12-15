"""Unit tests for OllamaProvider and ProviderManager using httpx.MockTransport."""

from __future__ import annotations

import json
import threading

import httpx
import pytest

from nexa.ai.base import AIRequestOptions, ChatMessage
from nexa.ai.manager import ProviderManager
from nexa.ai.ollama_provider import OllamaProvider
from nexa.core.exceptions import (
    ModelNotFoundError,
    ProviderResponseError,
    ProviderUnavailableError,
)


def test_health_check_ready_when_model_present() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5:1.5b"}]})
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.22"})
        return httpx.Response(404)

    provider = OllamaProvider(transport=httpx.MockTransport(handler))
    status = provider.health_check("qwen2.5:1.5b")
    assert status.available is True
    assert status.model_ready is True
    assert status.version == "0.40.22"


def test_health_check_reports_missing_model() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "llama3:8b"}]})
        return httpx.Response(200, json={"version": "0.40.22"})

    provider = OllamaProvider(transport=httpx.MockTransport(handler))
    status = provider.health_check("qwen2.5:1.5b")
    assert status.available is True
    assert status.model_ready is False
    assert "ollama pull qwen2.5:1.5b" in status.message


def test_health_check_handles_connection_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    provider = OllamaProvider(transport=httpx.MockTransport(handler))
    status = provider.health_check("qwen2.5:1.5b")
    assert status.available is False
    assert status.model_ready is False
    assert "offline" in status.message.lower()


def test_chat_stream_yields_tokens_and_handles_cancellation() -> None:
    ndjson = "\n".join(
        [
            json.dumps({"model": "qwen2.5:1.5b", "message": {"content": "Hello "}, "done": False}),
            json.dumps({"model": "qwen2.5:1.5b", "message": {"content": "world"}, "done": False}),
            json.dumps({"model": "qwen2.5:1.5b", "message": {"content": "!"}, "done": True}),
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        return httpx.Response(200, text=ndjson)

    provider = OllamaProvider(transport=httpx.MockTransport(handler))
    options = AIRequestOptions(model="qwen2.5:1.5b")
    chunks = list(provider.chat_stream([ChatMessage(role="user", content="Hi")], options))
    assert "".join(c.content for c in chunks) == "Hello world!"

    cancel_event = threading.Event()
    partial: list[str] = []
    for chunk in provider.chat_stream(
        [ChatMessage(role="user", content="Hi")],
        options,
        cancel_event=cancel_event,
    ):
        partial.append(chunk.content)
        cancel_event.set()
    assert partial == ["Hello "]


def test_chat_stream_raises_model_not_found_and_malformed_json() -> None:
    def missing_model(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model not found"})

    provider_404 = OllamaProvider(transport=httpx.MockTransport(missing_model))
    with pytest.raises(ModelNotFoundError):
        list(
            provider_404.chat_stream(
                [ChatMessage(role="user", content="Hi")],
                AIRequestOptions(model="qwen2.5:1.5b"),
            )
        )

    def bad_json(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="{not-json\n")

    provider_bad = OllamaProvider(transport=httpx.MockTransport(bad_json))
    with pytest.raises(ProviderResponseError):
        list(
            provider_bad.chat_stream(
                [ChatMessage(role="user", content="Hi")],
                AIRequestOptions(model="qwen2.5:1.5b"),
            )
        )


def test_provider_manager_switches_providers() -> None:
    def ok_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"models": []})

    manager = ProviderManager()
    manager.register(OllamaProvider(transport=httpx.MockTransport(ok_handler)), set_active=True)
    assert manager.list_providers() == ["ollama"]

    with pytest.raises(ProviderUnavailableError):
        manager.set_active("missing")
