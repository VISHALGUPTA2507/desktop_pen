---
name: ollama-local-ai
description: >-
  Best practices for integrating local Ollama inference with Qwen2.5 1.5B (and
  swappable local models) on 8 GB RAM / 4 GB VRAM Windows hardware. Use when
  building the AI provider abstraction, Ollama HTTP client, streaming, model
  health checks, or memory-safe inference tuning.
---

# Ollama Local AI

## Description
Defines how NEXA connects to a local Ollama server (`http://127.0.0.1:11434`), abstracts providers behind a swappable interface, and tunes Qwen2.5 1.5B for 8 GB system RAM and 4 GB NVIDIA GTX 1650 VRAM.

## Responsibilities
- Maintain `AIProvider` protocol (`ai/base.py`) and `ProviderManager` (`ai/manager.py`).
- Implement `OllamaProvider` (`ai/ollama_provider.py`) using Ollama's local REST API (`/api/chat`, `/api/tags`, `/api/version`).
- Tune context windows, timeouts, streaming, and graceful offline/missing-model handling.

## Step-by-Step Implementation Instructions
1. **Provider Abstraction**: Define an abstract `AIProvider` protocol with `health_check()`, `list_models()`, `chat_stream(messages, options, cancel_event)`, and `chat(...)` returning normalized `AIMessage` / `AIStreamChunk` dataclasses.
2. **Local-Only Endpoint**: Default to `http://127.0.0.1:11434`. Never embed external cloud keys or paid fallback endpoints.
3. **Hardware-Aware Defaults (GTX 1650 4 GB VRAM / 8 GB RAM)**:
   - Default model: `qwen2.5:1.5b` (~1.0 GB quantized weights, fits comfortably in 4 GB VRAM alongside Windows display memory).
   - Keep `num_ctx` modest by default (e.g., `2048` or `4096`) to avoid KV-cache VRAM overflow and system RAM swapping.
   - Use streaming (`"stream": true`) over NDJSON HTTP lines so first-token latency stays low and memory stays flat.
4. **Resilience & Diagnostics**:
   - Check `/api/tags` on startup or demand to verify Ollama is running AND `qwen2.5:1.5b` is pulled.
   - Return actionable, plain-language errors if Ollama is not running (`ollama serve`) or the model is missing (`ollama pull qwen2.5:1.5b`).
5. **Cancellation**: Support aborting an active stream cleanly by closing the HTTP stream when the user cancels.

## Coding Standards
- Use lightweight `httpx` (streaming) or standard-library `urllib.request`; avoid heavy client SDKs if unnecessary.
- Never let Ollama-specific JSON schemas leak into `ui/` or `storage/`; normalize responses inside `ai/ollama_provider.py`.
- Keep system prompts and model parameters configurable via `AIConfig`.

## Testing Requirements
- Unit test `OllamaProvider` and `ProviderManager` with mocked HTTP responses / `httpx.MockTransport` covering: normal streaming, multi-turn history, connection refused, HTTP 404 (missing model), malformed JSON line, and user cancellation.
- Optional live smoke test marked `@pytest.mark.integration` that skips cleanly if `127.0.0.1:11434` is unreachable.

## Common Errors and Solutions
- **`ConnectionRefusedError` on port 11434**: Ollama service isn't running; prompt user to start Ollama (`ollama serve` or launch Ollama desktop app).
- **HTTP 404 `model 'qwen2.5:1.5b' not found`**: Model not pulled yet; guide user to run `ollama pull qwen2.5:1.5b`.
- **High RAM/VRAM spike or slow CPU fallback**: Reduce `num_ctx` (e.g., to `2048`), close GPU-heavy apps, or confirm GPU offload via `ollama ps`.
