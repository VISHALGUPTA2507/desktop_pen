"""Typed models for NEXA Phase 4 automation actions and security tiers."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any


class ActionTier(StrEnum):
    """Three-level security classification for desktop automation."""

    SAFE = "level_1_safe"
    CONFIRM = "level_2_confirm"
    RESTRICTED = "level_3_restricted"


class ApprovalStatus(StrEnum):
    """Authorization outcome recorded before action execution."""

    AUTO_ALLOWED = "auto_allowed"
    CONFIRMED = "confirmed"
    DENIED = "denied"
    BLOCKED = "blocked"


class ExecutionStatus(StrEnum):
    """Outcome of an attempted automation action."""

    PENDING = "pending"
    SUCCESS = "success"
    CLARIFY = "clarify"
    DUPLICATE = "duplicate"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMEOUT = "timeout"
    REJECTED = "rejected"


@dataclass(frozen=True, slots=True)
class ActionRequest:
    """Validated request describing a single proposed automation action."""

    action_name: str
    target: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    source: str = "text"
    explicit_user_consent: bool = False
    action_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    requested_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


@dataclass(frozen=True, slots=True)
class ActionResult:
    """Normalized execution result returned to UI, voice, and audit logs."""

    action_id: str
    action_name: str
    tier: ActionTier
    approval_status: ApprovalStatus
    execution_status: ExecutionStatus
    message: str
    data: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
