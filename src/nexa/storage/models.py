"""Typed persistence records for NEXA SQLite storage."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ConversationRecord:
    """Persisted conversation metadata."""

    id: int
    title: str
    model_name: str
    created_at: str
    updated_at: str


@dataclass(frozen=True, slots=True)
class MessageRecord:
    """Persisted chat message belonging to a conversation."""

    id: int
    conversation_id: int
    role: str
    content: str
    created_at: str


@dataclass(frozen=True, slots=True)
class AuditLogRecord:
    """Persisted Phase 4 automation action audit log entry."""

    id: int
    action_id: str
    action_name: str
    target: str
    permission_tier: str
    approval_status: str
    execution_status: str
    timestamp: str
    error_details: str | None = None


@dataclass(frozen=True, slots=True)
class MemoryRecord:
    """Persisted user-approved personal memory entry."""

    id: int
    memory_key: str
    category: str
    content: str
    keywords: str
    source: str
    confidence: float
    created_at: str
    updated_at: str
    last_used_at: str | None = None


@dataclass(frozen=True, slots=True)
class TaskRecord:
    """Persisted personal task item."""

    id: int
    title: str
    description: str
    status: str
    priority: str
    due_at: str | None
    completed_at: str | None
    created_at: str
    updated_at: str


@dataclass(frozen=True, slots=True)
class ReminderRecord:
    """Persisted local scheduled reminder optionally linked to a task."""

    id: int
    task_id: int | None
    title: str
    message: str
    remind_at: str
    status: str
    snooze_count: int
    notified_at: str | None
    created_at: str
    updated_at: str
