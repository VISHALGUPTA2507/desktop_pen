"""State machine and animation timing model for the NEXA companion mascot."""

from __future__ import annotations

import math
from enum import StrEnum

from PySide6.QtCore import QObject, QTimer, Signal


class CompanionState(StrEnum):
    """Visual expression states for the NEXA companion mascot."""

    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    HAPPY = "happy"
    SLEEPING = "sleeping"
    ERROR = "error"


class MascotStateMachine(QObject):
    """Manages mascot expressions, blinking, hover response, and smooth blends."""

    state_changed = Signal(str)
    frame_updated = Signal()

    def __init__(
        self,
        *,
        happy_duration_ms: int = 2500,
        sleep_timeout_ms: int = 120_000,
        fps: int = 24,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._state = CompanionState.IDLE
        self._previous_state = CompanionState.IDLE
        self._animations_enabled = True
        self._hovered = False
        self._hover_level = 0.0
        self._transition_progress = 1.0
        self._phase = 0.0
        self._blink_amount = 0.0  # 0.0 = open, 1.0 = closed
        self._blink_timer_ms = 0
        self._next_blink_ms = 3600
        self._tick_ms = max(20, int(1000 / max(1, fps)))
        self._active = True

        self._frame_timer = QTimer(self)
        self._frame_timer.setInterval(self._tick_ms)
        self._frame_timer.timeout.connect(self._on_tick)

        self._happy_timer = QTimer(self)
        self._happy_timer.setSingleShot(True)
        self._happy_timer.setInterval(happy_duration_ms)
        self._happy_timer.timeout.connect(self._on_happy_timeout)

        self._sleep_timer = QTimer(self)
        self._sleep_timer.setSingleShot(True)
        self._sleep_timer.setInterval(sleep_timeout_ms)
        self._sleep_timer.timeout.connect(self._on_sleep_timeout)

        self._sync_timers()

    @property
    def state(self) -> CompanionState:
        """Return current mascot state."""
        return self._state

    @property
    def animations_enabled(self) -> bool:
        """Return whether periodic animations are enabled."""
        return self._animations_enabled

    @property
    def is_hovered(self) -> bool:
        """Return whether the cursor is hovering over the mascot."""
        return self._hovered

    @property
    def hover_level(self) -> float:
        """Return smooth hover glow/perk factor in [0.0, 1.0]."""
        return self._hover_level

    @property
    def transition_progress(self) -> float:
        """Return state transition blend factor in [0.0, 1.0]."""
        return self._transition_progress

    @property
    def phase(self) -> float:
        """Return continuous phase angle in radians for gentle motion."""
        return self._phase

    @property
    def blink_amount(self) -> float:
        """Return current eye blink closure in [0.0, 1.0]."""
        return self._blink_amount

    @property
    def bob_offset(self) -> float:
        """Return subtle vertical float offset in pixels."""
        if not self._animations_enabled:
            return 0.0
        if self._state == CompanionState.SLEEPING:
            return math.sin(self._phase * 0.8) * 1.2
        if self._state == CompanionState.HAPPY:
            return -abs(math.sin(self._phase * 2.5)) * 3.5
        return math.sin(self._phase * 1.4) * 2.2

    def set_animations_enabled(self, enabled: bool) -> None:
        """Enable or disable continuous animation ticks."""
        self._animations_enabled = enabled
        if not enabled:
            self._blink_amount = 0.0
            self._transition_progress = 1.0
            self._hover_level = 1.0 if self._hovered else 0.0
        self._sync_timers()
        self.frame_updated.emit()

    def set_active(self, active: bool) -> None:
        """Pause or resume animation timer when widget visibility changes."""
        self._active = active
        self._sync_timers()

    def set_hovered(self, hovered: bool) -> None:
        """Trigger subtle friendly reaction on mouse hover."""
        if self._hovered == hovered:
            return
        self._hovered = hovered
        if hovered and self._state == CompanionState.SLEEPING:
            self.set_state(CompanionState.IDLE)
        elif hovered:
            self.record_interaction()
        if not self._animations_enabled:
            self._hover_level = 1.0 if hovered else 0.0
        self.frame_updated.emit()

    def record_interaction(self) -> None:
        """Wake from SLEEPING and reset the inactivity sleep countdown."""
        if self._state == CompanionState.SLEEPING:
            self.set_state(CompanionState.IDLE)
            return
        if self._state == CompanionState.IDLE:
            self._sleep_timer.start()

    def set_state(self, new_state: CompanionState) -> None:
        """Transition smoothly to a new CompanionState."""
        if new_state == self._state:
            if new_state == CompanionState.HAPPY:
                self._happy_timer.start()
            elif new_state == CompanionState.IDLE:
                self._sleep_timer.start()
            return

        self._previous_state = self._state
        self._state = new_state
        self._transition_progress = 0.0 if self._animations_enabled else 1.0

        self._happy_timer.stop()
        self._sleep_timer.stop()
        if new_state == CompanionState.HAPPY:
            self._happy_timer.start()
        elif new_state == CompanionState.IDLE:
            self._sleep_timer.start()

        self.state_changed.emit(new_state.value)
        self.frame_updated.emit()

    def _on_happy_timeout(self) -> None:
        if self._state == CompanionState.HAPPY:
            self.set_state(CompanionState.IDLE)

    def _on_sleep_timeout(self) -> None:
        if self._state == CompanionState.IDLE and not self._hovered:
            self.set_state(CompanionState.SLEEPING)

    def _sync_timers(self) -> None:
        if self._active and self._animations_enabled:
            if not self._frame_timer.isActive():
                self._frame_timer.start()
        else:
            self._frame_timer.stop()

        if self._state == CompanionState.IDLE and self._active:
            if not self._sleep_timer.isActive():
                self._sleep_timer.start()
        else:
            self._sleep_timer.stop()

    def _on_tick(self) -> None:
        dt = self._tick_ms / 1000.0
        self._phase = (self._phase + dt * 2.2) % (math.pi * 200.0)

        if self._transition_progress < 1.0:
            self._transition_progress = min(1.0, self._transition_progress + dt * 4.5)

        target_hover = 1.0 if self._hovered else 0.0
        if self._hover_level < target_hover:
            self._hover_level = min(1.0, self._hover_level + dt * 5.0)
        elif self._hover_level > target_hover:
            self._hover_level = max(0.0, self._hover_level - dt * 4.0)

        self._update_blink()
        self.frame_updated.emit()

    def _update_blink(self) -> None:
        if self._state in (CompanionState.SLEEPING, CompanionState.HAPPY, CompanionState.LISTENING):
            self._blink_amount = 0.0
            return
        self._blink_timer_ms += self._tick_ms
        if self._blink_timer_ms < self._next_blink_ms:
            self._blink_amount = 0.0
            return

        blink_elapsed = self._blink_timer_ms - self._next_blink_ms
        blink_duration = 170
        if blink_elapsed >= blink_duration:
            self._blink_timer_ms = 0
            self._next_blink_ms = 3400 if self._hovered else 4200
            self._blink_amount = 0.0
            return

        progress = blink_elapsed / blink_duration
        self._blink_amount = math.sin(progress * math.pi)
