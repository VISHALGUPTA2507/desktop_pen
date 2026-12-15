"""Local SQLite reminder lifecycle service and QTimer scheduler for NEXA."""

from __future__ import annotations

from nexa.reminders.scheduler import (
    DEFAULT_POLL_INTERVAL_MS,
    MAX_POLL_INTERVAL_MS,
    MIN_POLL_INTERVAL_MS,
    ReminderScheduler,
)
from nexa.reminders.service import (
    ACTIVE_REMINDER_STATUSES,
    MAX_REMINDER_MESSAGE_LEN,
    MAX_REMINDER_TITLE_LEN,
    VALID_REMINDER_STATUSES,
    ReminderActionOutcome,
    ReminderDeliveryPayload,
    ReminderService,
    format_reminder_notification,
)

__all__ = [
    "ACTIVE_REMINDER_STATUSES",
    "DEFAULT_POLL_INTERVAL_MS",
    "MAX_POLL_INTERVAL_MS",
    "MAX_REMINDER_MESSAGE_LEN",
    "MAX_REMINDER_TITLE_LEN",
    "MIN_POLL_INTERVAL_MS",
    "ReminderActionOutcome",
    "ReminderDeliveryPayload",
    "ReminderScheduler",
    "ReminderService",
    "VALID_REMINDER_STATUSES",
    "format_reminder_notification",
]
