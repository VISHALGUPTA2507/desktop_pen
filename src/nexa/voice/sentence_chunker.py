"""Incremental sentence splitter for low-latency streaming TTS."""

from __future__ import annotations

import re

_MARKDOWN_NOISE_RE = re.compile(r"[`*_#]+")
_WHITESPACE_RE = re.compile(r"\s+")
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def clean_text_for_speech(text: str) -> str:
    """Strip common markdown markers so TTS reads natural prose cleanly."""
    cleaned = _MARKDOWN_NOISE_RE.sub("", text)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


class SentenceChunker:
    """Buffers streamed LLM tokens and yields speakable sentence chunks."""

    def __init__(self, *, min_chunk_chars: int = 16) -> None:
        self._min_chunk_chars = max(4, min_chunk_chars)
        self._buffer: list[str] = []

    def push(self, token: str) -> list[str]:
        """Append a streamed token and return any complete ready sentences."""
        if not token:
            return []
        self._buffer.append(token)
        joined = "".join(self._buffer)

        parts = _SENTENCE_END_RE.split(joined)
        if len(parts) <= 1:
            return []

        ready: list[str] = []
        remainder = parts[-1]
        carry = ""

        for segment in parts[:-1]:
            candidate = f"{carry} {segment}".strip() if carry else segment.strip()
            cleaned = clean_text_for_speech(candidate)
            if len(cleaned) < self._min_chunk_chars:
                carry = candidate
                continue
            ready.append(cleaned)
            carry = ""

        if carry:
            remainder = f"{carry} {remainder}".strip()
        self._buffer = [remainder] if remainder else []
        return ready

    def flush(self) -> list[str]:
        """Return any remaining buffered text at the end of a stream."""
        joined = clean_text_for_speech("".join(self._buffer))
        self._buffer.clear()
        return [joined] if joined else []
