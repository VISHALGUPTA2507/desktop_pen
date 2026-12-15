"""Live integration smoke test against local Ollama (skipped if unreachable)."""

from __future__ import annotations

import pytest

from nexa.ai.base import AIRequestOptions, ChatMessage
from nexa.ai.ollama_provider import OllamaProvider


@pytest.mark.integration
def test_live_ollama_qwen25_15b_streams_response() -> None:
    provider = OllamaProvider(base_url="http://127.0.0.1:11434", timeout_seconds=30.0)
    health = provider.health_check("qwen2.5:1.5b")
    if not health.available:
        pytest.skip("Local Ollama service is not reachable from this environment.")
    if not health.model_ready:
        pytest.skip("Model qwen2.5:1.5b is not downloaded locally.")

    reply = provider.chat(
        [ChatMessage(role="user", content="Reply with the single word READY.")],
        AIRequestOptions(model="qwen2.5:1.5b", num_ctx=512, temperature=0.0),
    )
    assert reply.strip() != ""
