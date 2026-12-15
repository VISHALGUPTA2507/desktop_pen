"""Unit tests for MascotStateMachine and MascotWidget rendering."""

from __future__ import annotations

from pytestqt.qtbot import QtBot

from nexa.ui.companion.mascot_widget import MascotWidget
from nexa.ui.companion.state_machine import CompanionState, MascotStateMachine


def test_state_machine_transitions_and_hover_wake(qtbot: QtBot) -> None:
    machine = MascotStateMachine(happy_duration_ms=80, sleep_timeout_ms=80)
    assert machine.state == CompanionState.IDLE

    machine.set_state(CompanionState.THINKING)
    assert machine.state == CompanionState.THINKING

    machine.set_state(CompanionState.SPEAKING)
    assert machine.state == CompanionState.SPEAKING

    machine.set_state(CompanionState.HAPPY)
    assert machine.state == CompanionState.HAPPY
    qtbot.waitUntil(lambda: machine.state == CompanionState.IDLE, timeout=1000)

    qtbot.waitUntil(lambda: machine.state == CompanionState.SLEEPING, timeout=1000)
    machine.set_hovered(True)
    assert machine.state == CompanionState.IDLE


def test_state_machine_disabling_animations_stops_timer(qtbot: QtBot) -> None:
    machine = MascotStateMachine()
    assert machine._frame_timer.isActive() is True

    machine.set_animations_enabled(False)
    assert machine._frame_timer.isActive() is False
    assert machine.bob_offset == 0.0

    machine.set_animations_enabled(True)
    assert machine._frame_timer.isActive() is True


def test_mascot_widget_renders_all_states_cleanly(qtbot: QtBot) -> None:
    machine = MascotStateMachine()
    widget = MascotWidget(machine, size=96)
    qtbot.addWidget(widget)
    widget.show()

    for state in CompanionState:
        machine.set_state(state)
        machine.set_hovered(state == CompanionState.IDLE)
        pixmap = widget.grab()
        assert not pixmap.isNull()
        assert pixmap.width() == 96
        assert pixmap.height() == 96

    widget.set_character_size(128)
    assert widget.width() == 128
    assert widget.height() == 128
    widget.close()
