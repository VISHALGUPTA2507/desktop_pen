---
name: ai-agent-engineering
description: >-
  Design patterns for NEXA's local AI companion behavior, prompt assembly,
  memory windowing, structured tool/action dispatch, and future voice or
  automation subsystems. Use when designing system prompts, conversation context
  builders, or agentic tool routing for small local LLMs like Qwen2.5 1.5B.
---

# AI Agent Engineering

## Description
Guides prompt engineering, bounded context-window assembly, memory retrieval, and safe tool/action execution tailored for compact local models (starting with Qwen2.5 1.5B).

## Responsibilities
- Build `ContextBuilder` / `ConversationService` combining system instructions, recent SQLite history, and optional user preferences within token budgets.
- Design future-ready tool/automation interfaces (`automation/`, `voice/`) gated by `security/`.
- Keep prompts concise and deterministic for small 1.5B parameter models.

## Step-by-Step Implementation Instructions
1. **Compact System Prompts**: Small local models (1.5B) degrade when overloaded with long rules. Keep the core system prompt short, direct, and role-focused.
2. **Sliding Context Window**: Retrieve only the last N turns (e.g., 8–12 messages) plus pinned user facts/memory summaries from SQLite so prompt size stays under `num_ctx` (e.g., 2048 tokens).
3. **Structured Tool Contract (Future Phases)**: Define tools with simple JSON schemas and explicit validation; always pass tool invocations through `security/permissions.py` before execution.
4. **Loop & Budget Guards**: Enforce `max_steps` (e.g., 3–5) on any future agentic tool loop to prevent infinite retries on a small local model.
5. **Graceful Degradation**: If a local model emits invalid JSON for a tool call, recover cleanly or ask the user instead of crashing.

## Coding Standards
- Separate prompt templates (`ai/prompts.py`) from transport (`ai/ollama_provider.py`) and persistence (`storage/`).
- Represent conversation messages with immutable/typed `ChatMessage(role, content, created_at)` models.
- Log prompt token estimates and response latency (never log sensitive user secrets).

## Testing Requirements
- Test context truncation / sliding-window logic with long synthetic histories to guarantee token/character caps are respected.
- Test tool-call parsing and `max_steps` guard with deterministic fake model outputs.

## Common Errors and Solutions
- **Model forgets earlier context or gets cut off**: Sliding window exceeded `num_ctx`; enforce a strict character/token budget in `ContextBuilder` before calling `AIProvider`.
- **1.5B model hallucinates tool JSON or loops**: Simplify tool schema, provide 1 concise example, and enforce strict schema validation + `max_steps` limit.
