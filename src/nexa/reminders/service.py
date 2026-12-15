"""Local reminder lifecycle service backed by SQLite ReminderRepository and TaskRepository."""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, tzinfo

from nexa.core.exceptions import PermissionDeniedError, ValidationError
from nexa.security.permissions import PermissionGate
from nexa.security.validators import reject_sensitive_content
from nexa.storage.models import ReminderRecord, TaskRecord
from nexa.storage.repositories import ReminderRepository, TaskRepository
from nexa.tasks.datetime_parser import parse_natural_datetime, resolve_timezone, to_utc_iso

logger = logging.getLogger(__name__)

VALID_REMINDER_STATUSES: frozenset[str] = frozenset(
    {"scheduled", "notified", "snoozed", "dismissed", "completed"}
)
ACTIVE_REMINDER_STATUSES: frozenset[str] = frozenset({"scheduled", "snoozed"})
_STATUS_ALIASES: dict[str, str] = {
    "pending": "scheduled",
    "triggered": "notified",
    "cancelled": "dismissed",
}

MAX_REMINDER_TITLE_LEN = 160
MAX_REMINDER_MESSAGE_LEN = 500
_MAX_QUERY_POOL = 200
_CONTROL_CHARS_SINGLE_LINE_RE = re.compile(r"[\x00-\x1f\x7f]")
_CONTROL_CHARS_MULTILINE_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _validate_reminder_id(reminder_id: int) -> int:
    if isinstance(reminder_id, bool) or not isinstance(reminder_id, int) or reminder_id <= 0:
        raise ValidationError("Reminder ID must be a positive integer.")
    return reminder_id


def _validate_title(title: str) -> str:
    if not isinstance(title, str) or "\x00" in title:
        raise ValidationError("Reminder title must be valid text.")
    cleaned = " ".join(_CONTROL_CHARS_SINGLE_LINE_RE.sub(" ", title).split())
    if not cleaned:
        raise ValidationError("Reminder title cannot be empty.")
    if len(cleaned) > MAX_REMINDER_TITLE_LEN:
        raise ValidationError(
            f"Reminder title exceeds maximum length of {MAX_REMINDER_TITLE_LEN} chars."
        )
    reject_sensitive_content(cleaned, context_label="reminders")
    return cleaned


def _validate_message(message: str) -> str:
    if not isinstance(message, str) or "\x00" in message:
        raise ValidationError("Reminder message must be valid text.")
    normalized = message.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _CONTROL_CHARS_MULTILINE_RE.sub("", normalized).strip()
    if len(cleaned) > MAX_REMINDER_MESSAGE_LEN:
        raise ValidationError(
            f"Reminder message exceeds maximum length of {MAX_REMINDER_MESSAGE_LEN} chars."
        )
    reject_sensitive_content(cleaned, context_label="reminders")
    return cleaned


def _validate_status(status: str | None) -> str | None:
    if status is None:
        return None
    if not isinstance(status, str):
        raise ValidationError(f"Unsupported reminder status '{status}'.")
    clean = status.strip().lower()
    clean = _STATUS_ALIASES.get(clean, clean)
    if clean not in VALID_REMINDER_STATUSES:
        raise ValidationError(f"Unsupported reminder status '{status}'.")
    return clean


def _validate_pagination_limit(limit: int) -> int:
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValidationError("Limit must be a positive integer.")
    return min(200, limit)


def _validate_pagination_offset(offset: int) -> int:
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValidationError("Offset must be a non-negative integer.")
    return offset


def _normalize_title_key(title: str) -> str:
    return " ".join(title.strip().lower().split())


def _parse_remind_at(
    remind_at: datetime | str,
    *,
    timezone_name: str | tzinfo | None = None,
    reference_now: datetime | None = None,
    allow_past: bool = False,
) -> str:
    if isinstance(remind_at, datetime):
        if remind_at.tzinfo is None or remind_at.utcoffset() is None:
            raise ValidationError("Reminder datetime must be timezone-aware.")
        ref = reference_now
        if ref is not None:
            if ref.tzinfo is None or ref.utcoffset() is None:
                raise ValidationError("Reference datetime must be timezone-aware.")
        else:
            ref = datetime.now(resolve_timezone(timezone_name))
        if not allow_past and remind_at.astimezone(UTC) < ref.astimezone(UTC):
            raise ValidationError(f"Reminder time '{remind_at.isoformat()}' is in the past.")
        return to_utc_iso(remind_at)
    if isinstance(remind_at, str):
        parsed = parse_natural_datetime(
            remind_at,
            reference_now=reference_now,
            timezone_name=timezone_name,
            allow_past=allow_past,
        )
        return to_utc_iso(parsed)
    raise ValidationError(
        "Reminder time must be a natural-language string or timezone-aware datetime."
    )


def format_reminder_notification(
    reminder: ReminderRecord,
    task: TaskRecord | None = None,
) -> tuple[str, str, str]:
    """Build (tray_title, tray_body, spoken_text) with safe task context."""
    tray_title = f"NEXA Reminder: {reminder.title}"
    body_parts: list[str] = []
    if reminder.message:
        body_parts.append(reminder.message)

    task_spoken = ""
    if task is not None:
        if task.status == "completed":
            task_context = f"Linked task completed: {task.title}"
        elif task.status == "cancelled":
            task_context = f"Linked task cancelled: {task.title}"
        else:
            task_context = f"Task: {task.title} ({task.priority} priority, {task.status})"
        body_parts.append(task_context)
        if task.title.strip().lower() != reminder.title.strip().lower():
            if task.status in {"completed", "cancelled"}:
                task_spoken = f" Note: linked task {task.title} is {task.status}."
            else:
                task_spoken = f" Related task: {task.title}."
    elif reminder.task_id is not None:
        body_parts.append("Linked task is no longer available.")

    tray_body = "\n".join(body_parts) if body_parts else reminder.title
    spoken_parts = [f"Reminder: {reminder.title}."]
    if reminder.message:
        spoken_parts.append(reminder.message.rstrip(".!?") + ".")
    if task_spoken:
        spoken_parts.append(task_spoken.strip())
    spoken_text = " ".join(spoken_parts)
    return tray_title, tray_body, spoken_text


@dataclass(frozen=True, slots=True)
class ReminderDeliveryPayload:
    """Claimed due reminder bundled with formatted notification and optional task context."""

    reminder: ReminderRecord
    task: TaskRecord | None
    tray_title: str
    tray_body: str
    spoken_text: str


@dataclass(frozen=True, slots=True)
class ReminderActionOutcome:
    """Normalized outcome for reminder lifecycle mutations and confirmation checks."""

    status: str
    reminder: ReminderRecord | None = None
    conflicting_reminders: tuple[ReminderRecord, ...] = ()
    message: str = ""


class ReminderService:
    """Coordinates SQLite reminder persistence, atomic claiming, and lifecycle policy."""

    def __init__(
        self,
        repository: ReminderRepository,
        *,
        task_repository: TaskRepository | None = None,
        permission_gate: PermissionGate | None = None,
        timezone_name: str | tzinfo | None = None,
    ) -> None:
        self._repo = repository
        self._task_repo = task_repository
        self._gate = permission_gate or PermissionGate(allow_system_actions=False)
        self._timezone_name = timezone_name
        self._claim_lock = threading.RLock()

    def create_reminder(
        self,
        title: str,
        remind_at: datetime | str,
        *,
        message: str = "",
        task_id: int | None = None,
        allow_duplicate: bool = False,
        allow_past: bool = False,
        timezone_name: str | tzinfo | None = None,
        reference_now: datetime | None = None,
    ) -> ReminderActionOutcome:
        """Validate inputs and schedule a persistent local reminder."""
        clean_title = _validate_title(title)
        clean_message = _validate_message(message)

        if task_id is not None:
            if isinstance(task_id, bool) or not isinstance(task_id, int) or task_id <= 0:
                raise ValidationError("Linked task ID must be a positive integer.")
            if self._task_repo is not None and self._task_repo.get_task(task_id) is None:
                raise ValidationError(f"Linked task {task_id} does not exist.")

        resolved_tz = timezone_name if timezone_name is not None else self._timezone_name
        remind_iso = _parse_remind_at(
            remind_at,
            timezone_name=resolved_tz,
            reference_now=reference_now,
            allow_past=allow_past,
        )

        if not allow_duplicate:
            dup = self._find_active_duplicate(clean_title, remind_iso)
            if dup is not None:
                return ReminderActionOutcome(
                    status="duplicate",
                    reminder=dup,
                    conflicting_reminders=(dup,),
                    message=f"An active reminder for '{dup.title}' at that time already exists.",
                )

        created = self._repo.create_reminder(
            title=clean_title,
            remind_at=remind_iso,
            message=clean_message,
            task_id=task_id,
            status="scheduled",
        )
        logger.info("Scheduled reminder id=%s task_id=%s", created.id, created.task_id)
        return ReminderActionOutcome(
            status="created",
            reminder=created,
            message=f"Scheduled reminder '{created.title}'.",
        )

    def get_reminder(self, reminder_id: int) -> ReminderRecord | None:
        """Fetch a single reminder by validated positive integer ID."""
        clean_id = _validate_reminder_id(reminder_id)
        return self._repo.get_reminder(clean_id)

    def list_reminders(
        self,
        *,
        status: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[ReminderRecord]:
        """List reminders ordered chronologically with optional normalized status filter."""
        clean_status = _validate_status(status)
        bounded_limit = _validate_pagination_limit(limit)
        bounded_offset = _validate_pagination_offset(offset)
        return self._repo.list_reminders(
            status=clean_status,
            limit=bounded_limit,
            offset=bounded_offset,
        )

    def list_due_reminders(
        self,
        *,
        now: datetime | None = None,
        limit: int = 20,
    ) -> list[ReminderRecord]:
        """Return currently due active reminders without claiming them."""
        bounded_limit = min(100, _validate_pagination_limit(limit))
        cutoff = self._resolve_cutoff_iso(now)
        return self._repo.list_due_reminders(now_iso=cutoff, limit=bounded_limit)

    def claim_due_reminders(
        self,
        *,
        now: datetime | None = None,
        limit: int = 20,
    ) -> list[ReminderDeliveryPayload]:
        """Atomically claim due or overdue reminders once to prevent duplicate delivery."""
        bounded_limit = min(100, _validate_pagination_limit(limit))
        cutoff = self._resolve_cutoff_iso(now)

        delivered: list[ReminderDeliveryPayload] = []
        with self._claim_lock:
            candidates = self._repo.list_due_reminders(now_iso=cutoff, limit=bounded_limit)
            for candidate in candidates:
                claimed = self._repo.claim_due_reminder(candidate.id, now_iso=cutoff)
                if claimed is None:
                    continue
                task = (
                    self._task_repo.get_task(claimed.task_id)
                    if claimed.task_id is not None and self._task_repo is not None
                    else None
                )
                tray_title, tray_body, spoken_text = format_reminder_notification(claimed, task)
                delivered.append(
                    ReminderDeliveryPayload(
                        reminder=claimed,
                        task=task,
                        tray_title=tray_title,
                        tray_body=tray_body,
                        spoken_text=spoken_text,
                    )
                )
                logger.info(
                    "Claimed due reminder id=%s task_id=%s status=%s",
                    claimed.id,
                    claimed.task_id,
                    claimed.status,
                )
        return delivered

    def snooze_reminder(
        self,
        reminder_id: int,
        *,
        new_remind_at: datetime | str | None = None,
        snooze_minutes: int = 10,
        timezone_name: str | tzinfo | None = None,
        reference_now: datetime | None = None,
    ) -> ReminderActionOutcome:
        """Snooze a reminder to a future UTC timestamp without losing task linkage."""
        clean_id = _validate_reminder_id(reminder_id)
        if isinstance(snooze_minutes, bool) or not isinstance(snooze_minutes, int):
            raise ValidationError("Snooze minutes must be a positive integer.")
        if new_remind_at is None and snooze_minutes <= 0:
            raise ValidationError("Snooze minutes must be greater than zero.")

        resolved_tz = timezone_name if timezone_name is not None else self._timezone_name
        ref = reference_now
        if ref is not None:
            if ref.tzinfo is None or ref.utcoffset() is None:
                raise ValidationError("Reference datetime must be timezone-aware.")
        else:
            ref = datetime.now(resolve_timezone(resolved_tz))

        if new_remind_at is None:
            target_iso = to_utc_iso(ref.astimezone(UTC) + timedelta(minutes=snooze_minutes))
        else:
            target_iso = _parse_remind_at(
                new_remind_at,
                timezone_name=resolved_tz,
                reference_now=ref,
                allow_past=False,
            )

        existing = self._repo.get_reminder(clean_id)
        if existing is None:
            return ReminderActionOutcome(
                status="not_found",
                message=f"Reminder {clean_id} was not found.",
            )
        if existing.status in {"dismissed", "completed"}:
            raise ValidationError(f"Reminder with status '{existing.status}' cannot be snoozed.")

        snoozed = self._repo.snooze_reminder(clean_id, target_iso)
        if snoozed is None:
            return ReminderActionOutcome(
                status="not_found",
                message=f"Reminder {clean_id} could not be snoozed.",
            )
        logger.info("Snoozed reminder id=%s snooze_count=%s", snoozed.id, snoozed.snooze_count)
        return ReminderActionOutcome(
            status="snoozed",
            reminder=snoozed,
            message=f"Snoozed reminder '{snoozed.title}'.",
        )

    def complete_reminder(self, reminder_id: int) -> ReminderActionOutcome:
        """Mark a reminder completed cleanly."""
        clean_id = _validate_reminder_id(reminder_id)
        existing = self._repo.get_reminder(clean_id)
        if existing is None:
            return ReminderActionOutcome(
                status="not_found",
                message=f"Reminder {clean_id} was not found.",
            )
        if existing.status == "dismissed":
            raise ValidationError("Dismissed reminders cannot be marked completed.")
        if existing.status == "completed":
            return ReminderActionOutcome(
                status="completed",
                reminder=existing,
                message=f"Reminder '{existing.title}' is already completed.",
            )

        updated = self._repo.update_status(clean_id, "completed")
        if updated is None:
            return ReminderActionOutcome(
                status="not_found",
                message=f"Reminder {clean_id} was not found.",
            )
        logger.info("Completed reminder id=%s", updated.id)
        return ReminderActionOutcome(
            status="completed",
            reminder=updated,
            message=f"Completed reminder '{updated.title}'.",
        )

    def dismiss_reminder(
        self,
        reminder_id: int,
        *,
        user_confirmed: bool = False,
    ) -> ReminderActionOutcome:
        """Dismiss/cancel a reminder only after explicit user confirmation."""
        clean_id = _validate_reminder_id(reminder_id)
        existing = self._repo.get_reminder(clean_id)
        if existing is None:
            return ReminderActionOutcome(
                status="not_found",
                message=f"Reminder {clean_id} was not found.",
            )

        try:
            self._gate.evaluate_automation_action("dismiss_reminder", user_confirmed=user_confirmed)
        except PermissionDeniedError:
            return ReminderActionOutcome(
                status="confirmation_required",
                reminder=existing,
                message=f"Confirmation required before dismissing reminder '{existing.title}'.",
            )

        if existing.status == "dismissed":
            return ReminderActionOutcome(
                status="dismissed",
                reminder=existing,
                message=f"Reminder '{existing.title}' is already dismissed.",
            )

        updated = self._repo.update_status(clean_id, "dismissed")
        if updated is None:
            return ReminderActionOutcome(
                status="not_found",
                message=f"Reminder {clean_id} was not found.",
            )
        logger.info("Dismissed reminder id=%s after confirmation", updated.id)
        return ReminderActionOutcome(
            status="dismissed",
            reminder=updated,
            message=f"Dismissed reminder '{updated.title}'.",
        )

    def cancel_reminder(
        self,
        reminder_id: int,
        *,
        user_confirmed: bool = False,
    ) -> ReminderActionOutcome:
        """Alias cancelling an active reminder safely to confirmation-gated dismissal."""
        return self.dismiss_reminder(reminder_id, user_confirmed=user_confirmed)

    def delete_reminder(
        self,
        reminder_id: int,
        *,
        user_confirmed: bool = False,
    ) -> ReminderActionOutcome:
        """Permanently delete a reminder only after explicit user confirmation."""
        clean_id = _validate_reminder_id(reminder_id)
        existing = self._repo.get_reminder(clean_id)
        if existing is None:
            return ReminderActionOutcome(
                status="not_found",
                message=f"Reminder {clean_id} was not found.",
            )

        try:
            self._gate.evaluate_automation_action("delete_reminder", user_confirmed=user_confirmed)
        except PermissionDeniedError:
            return ReminderActionOutcome(
                status="confirmation_required",
                reminder=existing,
                message=f"Confirmation required before deleting reminder '{existing.title}'.",
            )

        deleted = self._repo.delete_reminder(clean_id)
        if not deleted:
            return ReminderActionOutcome(
                status="not_found",
                message=f"Reminder {clean_id} was not found.",
            )
        logger.info("Deleted reminder id=%s after confirmation", clean_id)
        return ReminderActionOutcome(
            status="deleted",
            reminder=existing,
            message=f"Deleted reminder '{existing.title}'.",
        )

    def _resolve_cutoff_iso(self, now: datetime | None) -> str:
        if now is not None:
            return to_utc_iso(now)
        return to_utc_iso(datetime.now(UTC))

    def _find_active_duplicate(self, clean_title: str, remind_iso: str) -> ReminderRecord | None:
        title_key = _normalize_title_key(clean_title)
        for status in ("scheduled", "snoozed"):
            for candidate in self._repo.list_reminders(status=status, limit=_MAX_QUERY_POOL):
                if (
                    _normalize_title_key(candidate.title) == title_key
                    and candidate.remind_at == remind_iso
                ):
                    return candidate
        return None
