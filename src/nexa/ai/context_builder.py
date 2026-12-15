"""Sliding-window prompt context builder for bounded local LLM memory."""

from __future__ import annotations

from collections.abc import Sequence

from nexa.ai.base import ChatMessage, ChatRole
from nexa.ai.prompts import DEFAULT_SYSTEM_PROMPT
from nexa.memory.service import DEFAULT_MAX_MEMORY_CONTEXT_CHARS, MemoryService
from nexa.storage.models import MemoryRecord


def _sanitize_raw_memory_text(raw_text: str) -> str:
    """Neutralize angle brackets and newlines so raw memory strings cannot forge XML/roles."""
    collapsed = " ".join(raw_text.split())
    return collapsed.replace("<", "(").replace(">", ")").strip()


class ContextBuilder:
    """Assembles bounded prompt messages to respect local RAM and VRAM limits."""

    def __init__(
        self,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_history_messages: int = 12,
        max_context_chars: int = 6000,
        max_memory_chars: int = DEFAULT_MAX_MEMORY_CONTEXT_CHARS,
    ) -> None:
        self._system_prompt = system_prompt.strip()
        self._max_history_messages = max(1, max_history_messages)
        self._max_context_chars = max(1, max_context_chars)
        self._max_memory_chars = max(120, max_memory_chars)

    def build(
        self,
        history: Sequence[tuple[str, str]],
        memories: Sequence[MemoryRecord | str] | None = None,
    ) -> list[ChatMessage]:
        """Build a prompt list from chronological `(role, content)` pairs and memories.

        Keeps the system instruction first, optionally attaches an isolated untrusted
        memory block within max_memory_chars (~800), and preserves recent turns within
        both message-count and character budgets.
        """
        messages: list[ChatMessage] = []
        used_chars = 0

        if self._system_prompt:
            messages.append(ChatMessage(role="system", content=self._system_prompt))
            used_chars += len(self._system_prompt)

        if memories:
            memory_block = self._build_memory_block(
                memories,
                remaining_budget=max(0, self._max_context_chars - used_chars),
            )
            if memory_block:
                messages.append(ChatMessage(role="system", content=memory_block))
                used_chars += len(memory_block)

        recent = list(history[-self._max_history_messages :])
        selected_reversed: list[ChatMessage] = []

        for raw_role, content in reversed(recent):
            if raw_role not in ("user", "assistant"):
                continue
            role: ChatRole = raw_role
            text = content.strip()
            if not text:
                continue
            if used_chars + len(text) > self._max_context_chars and selected_reversed:
                break
            if used_chars + len(text) > self._max_context_chars:
                remaining = max(120, self._max_context_chars - used_chars)
                text = text[-remaining:]
            selected_reversed.append(ChatMessage(role=role, content=text))
            used_chars += len(text)

        selected_reversed.reverse()
        messages.extend(selected_reversed)
        return messages

    def _build_memory_block(
        self,
        memories: Sequence[MemoryRecord | str],
        *,
        remaining_budget: int,
    ) -> str:
        """Format MemoryRecord or raw string notes strictly within budget."""
        budget = min(self._max_memory_chars, max(0, remaining_budget))
        if budget <= 0:
            return ""

        record_items: list[MemoryRecord] = []
        for idx, item in enumerate(memories):
            if isinstance(item, MemoryRecord):
                record_items.append(item)
            else:
                cleaned = _sanitize_raw_memory_text(str(item))
                if cleaned:
                    record_items.append(
                        MemoryRecord(
                            id=-(idx + 1),
                            memory_key=f"note_{idx}",
                            category="fact",
                            content=cleaned,
                            keywords="",
                            source="explicit",
                            confidence=1.0,
                            created_at="",
                            updated_at="",
                            last_used_at=None,
                        )
                    )
        if not record_items:
            return ""
        block = MemoryService.format_context_block(record_items, max_chars=budget)
        if len(block) > budget:
            return ""
        return block
