"""Lightweight QTimer-based reminder scheduler with tray and VoiceManager integration."""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Callable
from datetime import datetime
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, QTimer, Signal, Slot

from nexa.core.exceptions import NexaError
from nexa.reminders.service import ReminderDeliveryPayload, ReminderService
from nexa.ui.companion.coordinator import CompanionCoordinator
from nexa.ui.companion.tray import TrayManager
from nexa.ui.voice_controls import VoiceBridge

if TYPE_CHECKING:
    from nexa.voice.manager import VoiceManager

logger = logging.getLogger(__name__)

MIN_POLL_INTERVAL_MS = 15_000
MAX_POLL_INTERVAL_MS = 30_000
DEFAULT_POLL_INTERVAL_MS = 20_000
_RETRY_FLUSH_MS = 2_000
_MAX_PENDING_ANNOUNCEMENTS = 20


class ReminderScheduler(QObject):
    """Polls SQLite via QTimer, recovers overdue reminders, and dispatches alerts."""

    reminder_triggered = Signal(object)
    reminder_delivery_failed = Signal(int, str)

    def __init__(
        self,
        service: ReminderService,
        *,
        tray: TrayManager | None = None,
        coordinator: CompanionCoordinator | None = None,
        voice_manager: VoiceManager | None = None,
        poll_interval_ms: int = DEFAULT_POLL_INTERVAL_MS,
        is_busy_callback: Callable[[], bool] | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._service = service
        self._tray = tray
        self._coordinator = coordinator
        self._voice_manager = voice_manager
        self._is_busy_callback = is_busy_callback
        self._poll_interval_ms = max(
            MIN_POLL_INTERVAL_MS, min(MAX_POLL_INTERVAL_MS, int(poll_interval_ms))
        )

        self._voice_bridge: VoiceBridge | None = (
            VoiceBridge(voice_manager, coordinator=coordinator, parent=self)
            if voice_manager is not None
            else None
        )
        self._pending_announcements: deque[tuple[int, str]] = deque()
        self._queued_ids: set[int] = set()
        self._checking = False
        self._shut_down = False

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(self._poll_interval_ms)
        self._poll_timer.timeout.connect(self.check_due_reminders)

        self._retry_timer = QTimer(self)
        self._retry_timer.setSingleShot(True)
        self._retry_timer.setInterval(_RETRY_FLUSH_MS)
        self._retry_timer.timeout.connect(self._flush_announcements)

        if self._coordinator is not None:
            self._coordinator.busy_changed.connect(self._on_state_unblocked)
            self._coordinator.listening_changed.connect(self._on_state_unblocked)
            self._coordinator.speaking_changed.connect(self._on_state_unblocked)
        if self._voice_bridge is not None:
            self._voice_bridge.speaking_changed.connect(self._on_state_unblocked)
            self._voice_bridge.voice_error.connect(self._on_voice_error)

    @property
    def poll_interval_ms(self) -> int:
        """Return configured polling interval in milliseconds (15,000-30,000 ms)."""
        return self._poll_interval_ms

    @property
    def is_running(self) -> bool:
        """Return True when periodic due-reminder polling is active."""
        return self._poll_timer.isActive() and not self._shut_down

    @property
    def pending_announcement_count(self) -> int:
        """Return count of deferred spoken reminder announcements waiting for quiet state."""
        return len(self._pending_announcements)

    def start(self, *, check_immediately: bool = True) -> None:
        """Start periodic reminder polling and optionally recover overdue items right away."""
        if self._shut_down:
            return
        if not self._poll_timer.isActive():
            self._poll_timer.start()
        if check_immediately:
            QTimer.singleShot(0, self.check_due_reminders)

    def stop(self) -> None:
        """Pause periodic polling without destroying queued notification metadata."""
        self._poll_timer.stop()
        self._retry_timer.stop()

    @Slot()
    def check_due_reminders(self, *, now: datetime | None = None) -> list[ReminderDeliveryPayload]:
        """Atomically claim and dispatch any due/overdue reminders cleanly."""
        if self._shut_down or self._checking:
            return []
        self._checking = True
        try:
            deliveries = self._service.claim_due_reminders(now=now)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to poll due reminders: %s", exc)
            return []
        finally:
            self._checking = False

        for payload in deliveries:
            self._dispatch_delivery(payload)
        self._flush_announcements()
        return deliveries

    def _dispatch_delivery(self, payload: ReminderDeliveryPayload) -> None:
        try:
            self.reminder_triggered.emit(payload)
            if self._coordinator is not None:
                self._coordinator.notify_reminder_triggered(payload)
            if self._tray is not None:
                self._tray.show_notification(payload.tray_title, payload.tray_body)
            self._enqueue_announcement(payload.reminder.id, payload.spoken_text)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Reminder delivery failed for reminder id=%s: %s",
                payload.reminder.id,
                exc,
            )
            self.reminder_delivery_failed.emit(
                payload.reminder.id,
                f"Failed to deliver reminder notification: {exc}",
            )

    def _enqueue_announcement(self, reminder_id: int, spoken_text: str) -> None:
        if self._voice_manager is None or self._voice_bridge is None:
            return
        if self._voice_manager.is_muted:
            return
        clean = spoken_text.strip()
        if not clean or reminder_id in self._queued_ids:
            return
        while len(self._pending_announcements) >= _MAX_PENDING_ANNOUNCEMENTS:
            dropped_id, _ = self._pending_announcements.popleft()
            self._queued_ids.discard(dropped_id)
        self._pending_announcements.append((reminder_id, clean))
        self._queued_ids.add(reminder_id)

    def _is_voice_blocked(self) -> bool:
        if self._voice_manager is None or self._voice_bridge is None:
            return True
        if self._voice_manager.is_recording:
            return True
        if self._voice_manager.is_speaking or self._voice_bridge.is_speaking:
            return True
        if self._coordinator is not None and (
            self._coordinator.is_busy or self._coordinator.is_speaking
        ):
            return True
        if self._is_busy_callback is not None and self._is_busy_callback():
            return True
        return False

    @Slot()
    def _flush_announcements(self) -> None:
        if self._shut_down or self._voice_manager is None or self._voice_bridge is None:
            return
        if not self._pending_announcements:
            return

        if self._voice_manager.is_muted:
            self._pending_announcements.clear()
            self._queued_ids.clear()
            return

        if self._is_voice_blocked():
            if not self._retry_timer.isActive():
                self._retry_timer.start()
            return

        reminder_id, text = self._pending_announcements.popleft()
        self._queued_ids.discard(reminder_id)
        try:
            self._voice_bridge.speak_text(text)
        except NexaError as exc:
            logger.warning("Deferred voice announcement for reminder id=%s: %s", reminder_id, exc)
            self.reminder_delivery_failed.emit(reminder_id, str(exc))

        if self._pending_announcements and not self._retry_timer.isActive():
            self._retry_timer.start()

    @Slot(bool)
    def _on_state_unblocked(self, active: bool) -> None:
        if not active and not self._shut_down and self._pending_announcements:
            self._flush_announcements()

    @Slot(str)
    def _on_voice_error(self, message: str) -> None:
        logger.warning("Reminder voice announcement error: %s", message)

    def shutdown(self) -> None:
        """Stop timers, clear queued speech, and shut down scheduler voice bridge cleanly."""
        if self._shut_down:
            return
        self._shut_down = True
        self.stop()
        self._pending_announcements.clear()
        self._queued_ids.clear()
        if self._voice_bridge is not None:
            self._voice_bridge.shutdown()
