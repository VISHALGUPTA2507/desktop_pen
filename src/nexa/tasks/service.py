"""Local task management service backed by SQLite TaskRepository."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import UTC, datetime, tzinfo

from nexa.core.exceptions import PermissionDeniedError, ValidationError
from nexa.security.permissions import PermissionGate
from nexa.security.validators import reject_sensitive_content
from nexa.storage.models import TaskRecord
from nexa.storage.repositories import UNSET, TaskRepository
from nexa.tasks.datetime_parser import parse_natural_datetime, resolve_timezone, to_utc_iso

logger = logging.getLogger(__name__)

VALID_TASK_STATUSES: frozenset[str] = frozenset(
    {"pending", "in_progress", "completed", "cancelled"}
)
VALID_TASK_PRIORITIES: frozenset[str] = frozenset({"low", "medium", "high", "urgent"})
ACTIVE_TASK_STATUSES: frozenset[str] = frozenset({"pending", "in_progress"})
MAX_TASK_TITLE_LEN = 160
MAX_TASK_DESCRIPTION_LEN = 2000
MAX_TASK_QUERY_LEN = 160
_MAX_QUERY_POOL = 500

_CONTROL_CHARS_SINGLE_LINE_RE = re.compile(r"[\x00-\x1f\x7f]")
_CONTROL_CHARS_MULTILINE_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _validate_task_id(task_id: int) -> int:
    if isinstance(task_id, bool) or not isinstance(task_id, int) or task_id <= 0:
        raise ValidationError("Task ID must be a positive integer.")
    return task_id


def _validate_pagination_limit(limit: int) -> int:
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValidationError("Limit must be a positive integer.")
    return min(200, limit)


def _validate_pagination_offset(offset: int) -> int:
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValidationError("Offset must be a non-negative integer.")
    return offset


def _validate_title(title: str) -> str:
    if not isinstance(title, str) or "\x00" in title:
        raise ValidationError("Task title must be valid text.")
    cleaned = " ".join(_CONTROL_CHARS_SINGLE_LINE_RE.sub(" ", title).split())
    if not cleaned:
        raise ValidationError("Task title cannot be empty.")
    if len(cleaned) > MAX_TASK_TITLE_LEN:
        raise ValidationError(f"Task title exceeds maximum length of {MAX_TASK_TITLE_LEN} chars.")
    reject_sensitive_content(cleaned, context_label="tasks")
    return cleaned


def _validate_description(description: str) -> str:
    if not isinstance(description, str) or "\x00" in description:
        raise ValidationError("Task description must be valid text.")
    normalized = description.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _CONTROL_CHARS_MULTILINE_RE.sub("", normalized).strip()
    if len(cleaned) > MAX_TASK_DESCRIPTION_LEN:
        raise ValidationError(
            f"Task description exceeds maximum length of {MAX_TASK_DESCRIPTION_LEN} chars."
        )
    reject_sensitive_content(cleaned, context_label="tasks")
    return cleaned


def _validate_status(status: str | None) -> str | None:
    if status is None:
        return None
    if not isinstance(status, str):
        raise ValidationError(f"Unsupported task status '{status}'.")
    clean = status.strip().lower()
    if clean not in VALID_TASK_STATUSES:
        raise ValidationError(f"Unsupported task status '{status}'.")
    return clean


def _validate_priority(priority: str | None) -> str | None:
    if priority is None:
        return None
    if not isinstance(priority, str):
        raise ValidationError(f"Unsupported task priority '{priority}'.")
    clean = priority.strip().lower()
    if clean not in VALID_TASK_PRIORITIES:
        raise ValidationError(f"Unsupported task priority '{priority}'.")
    return clean


def _normalize_title_key(title: str) -> str:
    return " ".join(title.strip().lower().split())


def _parse_due_value(
    due_at: datetime | str | None,
    *,
    timezone_name: str | tzinfo | None = None,
    reference_now: datetime | None = None,
    allow_past: bool = False,
) -> str | None:
    if due_at is None:
        return None
    if isinstance(due_at, datetime):
        if due_at.tzinfo is None or due_at.utcoffset() is None:
            raise ValidationError("Due datetime must be timezone-aware.")
        ref = reference_now
        if ref is not None:
            if ref.tzinfo is None or ref.utcoffset() is None:
                raise ValidationError("Reference datetime must be timezone-aware.")
        else:
            ref = datetime.now(resolve_timezone(timezone_name))
        if not allow_past and due_at.astimezone(UTC) < ref.astimezone(UTC):
            raise ValidationError(f"Due date/time '{due_at.isoformat()}' is in the past.")
        return to_utc_iso(due_at)
    if isinstance(due_at, str):
        parsed = parse_natural_datetime(
            due_at,
            reference_now=reference_now,
            timezone_name=timezone_name,
            allow_past=allow_past,
        )
        return to_utc_iso(parsed)
    raise ValidationError(
        "Due date/time must be a natural-language string, timezone-aware datetime, or None."
    )


@dataclass(frozen=True, slots=True)
class TaskActionOutcome:
    """Normalized outcome for task mutations, duplicates, and confirmation gating."""

    status: str
    task: TaskRecord | None = None
    conflicting_tasks: tuple[TaskRecord, ...] = ()
    message: str = ""


class TaskService:
    """Validates and orchestrates personal task CRUD, search, and lifecycle safety."""

    def __init__(
        self,
        repository: TaskRepository,
        *,
        permission_gate: PermissionGate | None = None,
        timezone_name: str | tzinfo | None = None,
    ) -> None:
        self._repo = repository
        self._gate = permission_gate or PermissionGate(allow_system_actions=False)
        self._timezone_name = timezone_name

    def create_task(
        self,
        title: str,
        *,
        description: str = "",
        priority: str = "medium",
        status: str = "pending",
        due_at: datetime | str | None = None,
        allow_duplicate: bool = False,
        allow_past_due: bool = False,
        timezone_name: str | tzinfo | None = None,
        reference_now: datetime | None = None,
    ) -> TaskActionOutcome:
        """Validate inputs and create a task while guarding against accidental duplicates."""
        clean_title = _validate_title(title)
        clean_desc = _validate_description(description)
        clean_priority = _validate_priority(priority)
        assert clean_priority is not None
        clean_status = _validate_status(status)
        assert clean_status is not None

        resolved_tz = timezone_name if timezone_name is not None else self._timezone_name
        due_iso = _parse_due_value(
            due_at,
            timezone_name=resolved_tz,
            reference_now=reference_now,
            allow_past=allow_past_due,
        )

        if not allow_duplicate and clean_status in ACTIVE_TASK_STATUSES:
            existing = self._find_active_duplicate(clean_title)
            if existing is not None:
                return TaskActionOutcome(
                    status="duplicate",
                    task=existing,
                    conflicting_tasks=(existing,),
                    message=(
                        f"An active task titled '{existing.title}' already exists "
                        f"(id={existing.id})."
                    ),
                )

        created = self._repo.create_task(
            title=clean_title,
            description=clean_desc,
            priority=clean_priority,
            status=clean_status,
            due_at=due_iso,
        )
        logger.info(
            "Created task id=%s status=%s priority=%s",
            created.id,
            created.status,
            created.priority,
        )
        return TaskActionOutcome(
            status="created",
            task=created,
            message=f"Created task '{created.title}'.",
        )

    def get_task(self, task_id: int) -> TaskRecord | None:
        """Fetch a single task by validated positive integer ID."""
        clean_id = _validate_task_id(task_id)
        return self._repo.get_task(clean_id)

    def list_tasks(
        self,
        *,
        status: str | None = None,
        priority: str | None = None,
        overdue_only: bool = False,
        due_before: datetime | str | None = None,
        limit: int = 50,
        offset: int = 0,
        timezone_name: str | tzinfo | None = None,
        reference_now: datetime | None = None,
    ) -> list[TaskRecord]:
        """List tasks with optional status, priority, due-cutoff, and overdue filtering."""
        clean_status = _validate_status(status)
        clean_priority = _validate_priority(priority)
        bounded_limit = _validate_pagination_limit(limit)
        bounded_offset = _validate_pagination_offset(offset)

        resolved_tz = timezone_name if timezone_name is not None else self._timezone_name
        due_before_iso = _parse_due_value(
            due_before,
            timezone_name=resolved_tz,
            reference_now=reference_now,
            allow_past=True,
        )

        if clean_priority is None and not overdue_only:
            return self._repo.list_tasks(
                status=clean_status,
                due_before=due_before_iso,
                limit=bounded_limit,
                offset=bounded_offset,
            )

        now_ref = reference_now or datetime.now(resolve_timezone(resolved_tz))
        now_iso = to_utc_iso(now_ref)
        effective_due_before = due_before_iso
        if overdue_only:
            effective_due_before = (
                min(due_before_iso, now_iso) if due_before_iso is not None else now_iso
            )

        pool = self._repo.list_tasks(
            status=clean_status,
            due_before=effective_due_before,
            limit=_MAX_QUERY_POOL,
            offset=0,
        )
        filtered: list[TaskRecord] = []
        for task in pool:
            if clean_priority is not None and task.priority != clean_priority:
                continue
            if overdue_only and task.status not in ACTIVE_TASK_STATUSES:
                continue
            filtered.append(task)
        return filtered[bounded_offset : bounded_offset + bounded_limit]

    def search_tasks(
        self,
        query: str,
        *,
        status: str | None = None,
        priority: str | None = None,
        limit: int = 20,
    ) -> list[TaskRecord]:
        """Search tasks safely by title/description substring with status & priority filters."""
        if not isinstance(query, str) or "\x00" in query:
            raise ValidationError("Search query must be valid text.")
        clean_query = " ".join(_CONTROL_CHARS_SINGLE_LINE_RE.sub(" ", query).split()).lower()
        if len(clean_query) > MAX_TASK_QUERY_LEN:
            raise ValidationError(
                f"Search query exceeds maximum length of {MAX_TASK_QUERY_LEN} chars."
            )
        clean_status = _validate_status(status)
        clean_priority = _validate_priority(priority)
        bounded_limit = _validate_pagination_limit(limit)

        pool = self._repo.list_tasks(status=clean_status, limit=_MAX_QUERY_POOL, offset=0)
        matches: list[TaskRecord] = []
        for task in pool:
            if clean_priority is not None and task.priority != clean_priority:
                continue
            if clean_query:
                haystack = f"{task.title}\n{task.description}".lower()
                if clean_query not in haystack:
                    continue
            matches.append(task)
            if len(matches) >= bounded_limit:
                break
        return matches

    def update_task(
        self,
        task_id: int,
        *,
        title: str | None = None,
        description: str | None = None,
        status: str | None = None,
        priority: str | None = None,
        due_at: object = UNSET,
        user_confirmed: bool = False,
        allow_duplicate: bool = False,
        allow_past_due: bool = False,
        timezone_name: str | tzinfo | None = None,
        reference_now: datetime | None = None,
    ) -> TaskActionOutcome:
        """Validate and update explicit fields on an existing task without silent overwrites."""
        clean_id = _validate_task_id(task_id)
        if (
            title is None
            and description is None
            and status is None
            and priority is None
            and due_at is UNSET
        ):
            raise ValidationError("At least one task field must be provided for update.")

        clean_title = _validate_title(title) if title is not None else None
        clean_desc = _validate_description(description) if description is not None else None
        clean_status = _validate_status(status)
        clean_priority = _validate_priority(priority)

        resolved_tz = timezone_name if timezone_name is not None else self._timezone_name
        due_arg: object = UNSET
        if due_at is not UNSET:
            if due_at is not None and not isinstance(due_at, (datetime, str)):
                raise ValidationError(
                    "Due date/time must be a natural-language string, "
                    "timezone-aware datetime, or None."
                )
            due_arg = _parse_due_value(
                due_at,
                timezone_name=resolved_tz,
                reference_now=reference_now,
                allow_past=allow_past_due,
            )

        existing = self._repo.get_task(clean_id)
        if existing is None:
            return TaskActionOutcome(status="not_found", message=f"Task {clean_id} was not found.")

        if existing.status == "cancelled" and clean_status == "completed":
            raise ValidationError("Cancelled tasks cannot be marked completed.")

        if clean_status == "cancelled":
            try:
                self._gate.evaluate_automation_action("cancel_task", user_confirmed=user_confirmed)
            except PermissionDeniedError:
                return TaskActionOutcome(
                    status="confirmation_required",
                    task=existing,
                    message=f"Confirmation required before cancelling task '{existing.title}'.",
                )

        target_status = clean_status if clean_status is not None else existing.status
        if (
            clean_title is not None
            and not allow_duplicate
            and target_status in ACTIVE_TASK_STATUSES
        ):
            dup = self._find_active_duplicate(clean_title, exclude_id=clean_id)
            if dup is not None:
                return TaskActionOutcome(
                    status="duplicate",
                    task=dup,
                    conflicting_tasks=(dup,),
                    message=(
                        f"Another active task titled '{dup.title}' already exists (id={dup.id})."
                    ),
                )

        updated = self._repo.update_task(
            clean_id,
            title=clean_title,
            description=clean_desc,
            status=clean_status,
            priority=clean_priority,
            due_at=due_arg,
        )
        if updated is None:
            return TaskActionOutcome(status="not_found", message=f"Task {clean_id} was not found.")

        logger.info(
            "Updated task id=%s status=%s priority=%s", updated.id, updated.status, updated.priority
        )
        return TaskActionOutcome(
            status="updated",
            task=updated,
            message=f"Updated task '{updated.title}'.",
        )

    def complete_task(self, task_id: int) -> TaskActionOutcome:
        """Mark an existing task completed without overwriting prior completion timestamps."""
        clean_id = _validate_task_id(task_id)
        existing = self._repo.get_task(clean_id)
        if existing is None:
            return TaskActionOutcome(status="not_found", message=f"Task {clean_id} was not found.")
        if existing.status == "cancelled":
            raise ValidationError("Cancelled tasks cannot be marked completed.")
        if existing.status == "completed":
            return TaskActionOutcome(
                status="completed",
                task=existing,
                message=f"Task '{existing.title}' is already completed.",
            )
        completed = self._repo.mark_completed(clean_id)
        if completed is None:
            return TaskActionOutcome(status="not_found", message=f"Task {clean_id} was not found.")
        logger.info("Completed task id=%s", completed.id)
        return TaskActionOutcome(
            status="completed",
            task=completed,
            message=f"Completed task '{completed.title}'.",
        )

    def cancel_task(self, task_id: int, *, user_confirmed: bool = False) -> TaskActionOutcome:
        """Cancel an existing task only after explicit user confirmation."""
        clean_id = _validate_task_id(task_id)
        existing = self._repo.get_task(clean_id)
        if existing is None:
            return TaskActionOutcome(status="not_found", message=f"Task {clean_id} was not found.")

        try:
            self._gate.evaluate_automation_action("cancel_task", user_confirmed=user_confirmed)
        except PermissionDeniedError:
            return TaskActionOutcome(
                status="confirmation_required",
                task=existing,
                message=f"Confirmation required before cancelling task '{existing.title}'.",
            )

        if existing.status == "cancelled":
            return TaskActionOutcome(
                status="cancelled",
                task=existing,
                message=f"Task '{existing.title}' is already cancelled.",
            )

        cancelled = self._repo.update_task(clean_id, status="cancelled")
        if cancelled is None:
            return TaskActionOutcome(status="not_found", message=f"Task {clean_id} was not found.")
        logger.info("Cancelled task id=%s after user confirmation", cancelled.id)
        return TaskActionOutcome(
            status="cancelled",
            task=cancelled,
            message=f"Cancelled task '{cancelled.title}'.",
        )

    def delete_task(self, task_id: int, *, user_confirmed: bool = False) -> TaskActionOutcome:
        """Permanently delete a task record only after explicit user confirmation."""
        clean_id = _validate_task_id(task_id)
        existing = self._repo.get_task(clean_id)
        if existing is None:
            return TaskActionOutcome(status="not_found", message=f"Task {clean_id} was not found.")

        try:
            self._gate.evaluate_automation_action("delete_task", user_confirmed=user_confirmed)
        except PermissionDeniedError:
            return TaskActionOutcome(
                status="confirmation_required",
                task=existing,
                message=f"Confirmation required before deleting task '{existing.title}'.",
            )

        deleted = self._repo.delete_task(clean_id)
        if not deleted:
            return TaskActionOutcome(status="not_found", message=f"Task {clean_id} was not found.")
        logger.info("Deleted task id=%s after user confirmation", clean_id)
        return TaskActionOutcome(
            status="deleted",
            task=existing,
            message=f"Deleted task '{existing.title}'.",
        )

    def _find_active_duplicate(
        self, clean_title: str, *, exclude_id: int | None = None
    ) -> TaskRecord | None:
        target_key = _normalize_title_key(clean_title)
        for status in ("pending", "in_progress"):
            for candidate in self._repo.list_tasks(status=status, limit=200):
                if exclude_id is not None and candidate.id == exclude_id:
                    continue
                if _normalize_title_key(candidate.title) == target_key:
                    return candidate
        return None
