"""Shared UI coordinator syncing Full Chat, Quick Chat, Tray, and Mascot state."""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from nexa.ai.base import AIHealthStatus
from nexa.automation.intent_router import IntentKind, IntentRouteResult
from nexa.ui.companion.state_machine import CompanionState, MascotStateMachine


class CompanionCoordinator(QObject):
    """Coordinates active AI stream locks, chat sync, and mascot intelligence."""

    busy_changed = Signal(bool)
    conversation_changed = Signal(int)
    messages_updated = Signal(int)
    health_updated = Signal(object)
    listening_changed = Signal(bool)
    speaking_changed = Signal(bool)
    mute_changed = Signal(bool)
    reminder_triggered = Signal(object)
    phase5_data_changed = Signal(str)
    audit_data_changed = Signal()
    model_changed = Signal(str)
    action_proposed = Signal(object)
    action_rejected = Signal(str)
    clarification_requested = Signal(str)

    open_quick_chat_requested = Signal()
    open_full_chat_requested = Signal()
    toggle_companion_requested = Signal()
    settings_requested = Signal()
    quit_requested = Signal()

    def __init__(
        self,
        state_machine: MascotStateMachine,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._machine = state_machine
        self._is_busy = False
        self._is_speaking = False
        self._active_conversation_id: int | None = None
        self._last_health: AIHealthStatus | None = None

    @property
    def state_machine(self) -> MascotStateMachine:
        """Return the shared MascotStateMachine."""
        return self._machine

    @property
    def is_busy(self) -> bool:
        """Return whether any UI surface is currently streaming an AI reply."""
        return self._is_busy

    @property
    def is_speaking(self) -> bool:
        """Return whether TTS audio playback is currently active."""
        return self._is_speaking

    @property
    def active_conversation_id(self) -> int | None:
        """Return the currently selected conversation ID across UI windows."""
        return self._active_conversation_id

    @property
    def last_health(self) -> AIHealthStatus | None:
        """Return the latest known AIHealthStatus, if any."""
        return self._last_health

    def set_active_conversation(self, conversation_id: int) -> None:
        """Broadcast active conversation selection across UI windows."""
        if self._active_conversation_id == conversation_id:
            return
        self._active_conversation_id = conversation_id
        self.conversation_changed.emit(conversation_id)

    def notify_health(self, status: AIHealthStatus) -> None:
        """Update mascot state and UI subscribers from an AI health check."""
        self._last_health = status
        self.health_updated.emit(status)
        if self._is_busy:
            return
        if not status.available or not status.model_ready:
            self._machine.set_state(CompanionState.ERROR)
        elif self._machine.state == CompanionState.ERROR:
            self._machine.set_state(CompanionState.IDLE)

    def begin_stream(self, conversation_id: int) -> bool:
        """Claim the single active stream lock and set mascot to THINKING."""
        if self._is_busy:
            return False
        self._is_busy = True
        self._active_conversation_id = conversation_id
        self.busy_changed.emit(True)
        self._machine.set_state(CompanionState.THINKING)
        return True

    def notify_stream_token(self) -> None:
        """Switch mascot from THINKING to SPEAKING when tokens start arriving."""
        if self._is_busy and self._machine.state != CompanionState.SPEAKING:
            self._machine.set_state(CompanionState.SPEAKING)

    def begin_listening(self) -> None:
        """Show LISTENING mascot state during explicit microphone capture."""
        self.listening_changed.emit(True)
        self._machine.set_state(CompanionState.LISTENING)

    def end_listening(self, *, restore_idle: bool = True) -> None:
        """Clear LISTENING state after capture stops or is cancelled."""
        self.listening_changed.emit(False)
        if restore_idle and not self._is_busy and self._machine.state == CompanionState.LISTENING:
            self._machine.set_state(CompanionState.IDLE)

    def notify_speaking_changed(self, speaking: bool) -> None:
        """Broadcast active TTS playback status and align mascot expression."""
        self._is_speaking = speaking
        self.speaking_changed.emit(speaking)
        if speaking:
            self._machine.set_state(CompanionState.SPEAKING)
        elif not self._is_busy and self._machine.state == CompanionState.SPEAKING:
            self._machine.set_state(CompanionState.HAPPY)

    def notify_mute_changed(self, muted: bool) -> None:
        """Synchronize voice mute toggle across UI windows."""
        self.mute_changed.emit(muted)

    def notify_phase5_data_changed(self, domain: str) -> None:
        """Notify Memory, Tasks, or Reminders panels to refresh from SQLite."""
        self.phase5_data_changed.emit(domain)

    def notify_audit_data_changed(self) -> None:
        """Notify Activity panel to refresh audit history from SQLite."""
        self.audit_data_changed.emit()

    def notify_model_changed(self, model_name: str) -> None:
        """Broadcast updated active Ollama model across Full Chat and Quick Chat."""
        self.model_changed.emit(model_name)

    def notify_reminder_triggered(self, payload: object) -> None:
        """Broadcast a triggered reminder alert across desktop surfaces safely."""
        self.reminder_triggered.emit(payload)
        if not self._is_busy and not self._is_speaking:
            self._machine.set_state(CompanionState.HAPPY)

    def notify_intent_route(self, result: IntentRouteResult) -> None:
        """Broadcast non-executing intent routing outcomes across Full Chat and Quick Chat."""
        if result.kind == IntentKind.ACTION and result.request is not None:
            self.action_proposed.emit(result)
            if not self._is_busy:
                self._machine.set_state(CompanionState.HAPPY)
            return

        if result.kind == IntentKind.CLARIFY:
            prompt = result.clarification_question or result.message
            self.clarification_requested.emit(prompt)
            return

        if result.kind == IntentKind.REJECTED:
            err = result.error or result.message or "Automation command rejected."
            self.action_rejected.emit(err)
            if not self._is_busy:
                self._machine.set_state(CompanionState.ERROR)

    def end_stream_success(self, conversation_id: int) -> None:
        """Release stream lock, show HAPPY (or keep SPEAKING if TTS active), and notify."""
        self._is_busy = False
        self._active_conversation_id = conversation_id
        self.busy_changed.emit(False)
        if not self._is_speaking:
            self._machine.set_state(CompanionState.HAPPY)
        self.messages_updated.emit(conversation_id)

    def end_stream_cancelled(self, conversation_id: int) -> None:
        """Release stream lock cleanly after cancellation."""
        self._is_busy = False
        self._active_conversation_id = conversation_id
        self.busy_changed.emit(False)
        self._machine.set_state(CompanionState.IDLE)
        self.messages_updated.emit(conversation_id)

    def end_stream_error(self, conversation_id: int) -> None:
        """Release stream lock and switch mascot to ERROR expression."""
        self._is_busy = False
        self._active_conversation_id = conversation_id
        self.busy_changed.emit(False)
        self._machine.set_state(CompanionState.ERROR)
        self.messages_updated.emit(conversation_id)
