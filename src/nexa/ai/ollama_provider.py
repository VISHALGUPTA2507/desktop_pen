"""Local Ollama HTTP provider using httpx streaming NDJSON."""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Iterator, Sequence
from typing import Any

import httpx

from nexa.ai.base import (
    AIHealthStatus,
    AIRequestOptions,
    AIStreamChunk,
    ChatMessage,
)
from nexa.core.exceptions import (
    ModelNotFoundError,
    ProviderResponseError,
    ProviderUnavailableError,
)
from nexa.security.validators import validate_local_endpoint

logger = logging.getLogger(__name__)


class OllamaProvider:
    """AIProvider implementation backed by a local Ollama HTTP server."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        timeout_seconds: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._base_url = validate_local_endpoint(base_url)
        self._timeout_seconds = timeout_seconds
        self._transport = transport

    @property
    def provider_name(self) -> str:
        """Return provider identifier."""
        return "ollama"

    def _build_client(self, read_timeout: float | None = None) -> httpx.Client:
        timeout = httpx.Timeout(
            connect=5.0,
            read=read_timeout if read_timeout is not None else self._timeout_seconds,
            write=10.0,
            pool=5.0,
        )
        return httpx.Client(
            base_url=self._base_url,
            timeout=timeout,
            transport=self._transport,
        )

    def health_check(self, model: str) -> AIHealthStatus:
        """Verify Ollama reachability, version, and model availability."""
        try:
            with self._build_client(read_timeout=5.0) as client:
                tags_resp = client.get("/api/tags")
                tags_resp.raise_for_status()
                models = self._extract_model_names(tags_resp.json())

                version: str | None = None
                try:
                    ver_resp = client.get("/api/version")
                    if ver_resp.status_code == 200:
                        version = str(ver_resp.json().get("version", "")) or None
                except (httpx.HTTPError, ValueError):
                    version = None
        except httpx.RequestError:
            return AIHealthStatus(
                available=False,
                provider_name=self.provider_name,
                model=model,
                model_ready=False,
                message=(f"Ollama is offline at {self._base_url}. Start Ollama and click Refresh."),
            )
        except (httpx.HTTPStatusError, ValueError) as exc:
            return AIHealthStatus(
                available=False,
                provider_name=self.provider_name,
                model=model,
                model_ready=False,
                message=f"Ollama health check failed: {exc}",
            )

        model_ready = model in models
        if not model_ready:
            return AIHealthStatus(
                available=True,
                provider_name=self.provider_name,
                model=model,
                model_ready=False,
                version=version,
                available_models=tuple(models),
                message=(
                    f"Ollama is running, but model '{model}' is not downloaded. "
                    f"Run: ollama pull {model}"
                ),
            )

        return AIHealthStatus(
            available=True,
            provider_name=self.provider_name,
            model=model,
            model_ready=True,
            version=version,
            available_models=tuple(models),
            message=f"Ollama Ready ({model})",
        )

    def list_models(self) -> list[str]:
        """List locally pulled Ollama models."""
        try:
            with self._build_client(read_timeout=5.0) as client:
                resp = client.get("/api/tags")
                resp.raise_for_status()
                return self._extract_model_names(resp.json())
        except httpx.RequestError as exc:
            raise ProviderUnavailableError(
                f"Cannot reach local Ollama at {self._base_url}. Ensure Ollama is running."
            ) from exc
        except (httpx.HTTPStatusError, ValueError) as exc:
            raise ProviderResponseError(f"Invalid response from Ollama /api/tags: {exc}") from exc

    def chat_stream(
        self,
        messages: Sequence[ChatMessage],
        options: AIRequestOptions,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[AIStreamChunk]:
        """Stream NDJSON chat completion chunks from local Ollama `/api/chat`."""
        payload = {
            "model": options.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": True,
            "options": {
                "num_ctx": options.num_ctx,
                "temperature": options.temperature,
            },
        }
        try:
            with self._build_client() as client:
                with client.stream("POST", "/api/chat", json=payload) as response:
                    self._raise_for_status(response, options.model)
                    for line in response.iter_lines():
                        if cancel_event is not None and cancel_event.is_set():
                            logger.info("Ollama stream cancelled by user.")
                            break
                        if not line:
                            continue
                        chunk = self._parse_stream_line(line, options.model)
                        yield chunk
                        if chunk.done:
                            break
        except httpx.RequestError as exc:
            if cancel_event is not None and cancel_event.is_set():
                return
            raise ProviderUnavailableError(
                f"Cannot connect to Ollama at {self._base_url}. "
                "Start the Ollama service and try again."
            ) from exc

    def chat(
        self,
        messages: Sequence[ChatMessage],
        options: AIRequestOptions,
        cancel_event: threading.Event | None = None,
    ) -> str:
        """Collect a streamed chat response into a single string."""
        parts = [chunk.content for chunk in self.chat_stream(messages, options, cancel_event)]
        return "".join(parts)

    @staticmethod
    def _extract_model_names(payload: Any) -> list[str]:
        if not isinstance(payload, dict):
            return []
        models = payload.get("models", [])
        if not isinstance(models, list):
            return []
        names: list[str] = []
        for entry in models:
            if isinstance(entry, dict) and entry.get("name"):
                names.append(str(entry["name"]))
        return names

    @staticmethod
    def _raise_for_status(response: httpx.Response, model: str) -> None:
        if response.status_code == 404:
            raise ModelNotFoundError(
                f"Model '{model}' was not found in Ollama. Run: ollama pull {model}"
            )
        if response.status_code >= 400:
            body = response.read().decode("utf-8", errors="replace").strip()
            raise ProviderResponseError(
                f"Ollama returned HTTP {response.status_code}: {body or 'Unknown error'}"
            )

    @staticmethod
    def _parse_stream_line(line: str, fallback_model: str) -> AIStreamChunk:
        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ProviderResponseError(f"Malformed JSON chunk from Ollama: {exc}") from exc

        if not isinstance(data, dict):
            raise ProviderResponseError("Unexpected non-object JSON chunk from Ollama.")

        if data.get("error"):
            raise ProviderResponseError(f"Ollama error: {data['error']}")

        message = data.get("message") or {}
        content = str(message.get("content", "")) if isinstance(message, dict) else ""
        done = bool(data.get("done", False))
        model = str(data.get("model") or fallback_model)
        return AIStreamChunk(content=content, done=done, model=model)
