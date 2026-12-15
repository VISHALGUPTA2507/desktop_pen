"""Explicit-consent local personal memory subsystem for NEXA."""

from __future__ import annotations

from nexa.memory.service import (
    DEFAULT_MAX_MEMORY_CONTEXT_CHARS,
    DEFAULT_TOP_K,
    VALID_MEMORY_CATEGORIES,
    DuplicateCheckResult,
    MemoryActionOutcome,
    MemoryService,
    extract_keywords,
    normalize_memory_key,
)

__all__ = [
    "DEFAULT_MAX_MEMORY_CONTEXT_CHARS",
    "DEFAULT_TOP_K",
    "DuplicateCheckResult",
    "MemoryActionOutcome",
    "MemoryService",
    "VALID_MEMORY_CATEGORIES",
    "extract_keywords",
    "normalize_memory_key",
]
