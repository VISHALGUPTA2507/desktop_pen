"""Unit tests for CompanionWindow interactions, dragging, and context menu."""

from __future__ import annotations

from PySide6.QtCore import QPoint, Qt
from pytestqt.qtbot import QtBot

from nexa.ui.companion.companion_window import CompanionWindow
from nexa.ui.companion.settings import CompanionSettings
from nexa.ui.companion.state_machine import MascotStateMachine


def test_companion_window_single_click_and_double_click(qtbot: QtBot) -> None:
    machine = MascotStateMachine()
    win = CompanionWindow(machine, CompanionSettings(), single_click_delay_ms=40)
    qtbot.addWidget(win)
    win.show()

    with qtbot.waitSignal(win.quick_chat_requested, timeout=1000):
        qtbot.mouseClick(win, Qt.MouseButton.LeftButton)

    quick_count = 0
    win.quick_chat_requested.connect(lambda: nonlocal_inc())

    def nonlocal_inc() -> None:
        nonlocal quick_count
        quick_count += 1

    with qtbot.waitSignal(win.full_chat_requested, timeout=1000):
        qtbot.mouseDClick(win, Qt.MouseButton.LeftButton)

    qtbot.wait(80)
    assert quick_count == 0
    win.close()


def test_companion_window_drag_updates_position_without_opening_chat(qtbot: QtBot) -> None:
    machine = MascotStateMachine()
    settings = CompanionSettings(position_x=100, position_y=100)
    win = CompanionWindow(machine, settings, single_click_delay_ms=40)
    qtbot.addWidget(win)
    win.show()

    opened = []
    win.quick_chat_requested.connect(lambda: opened.append(True))

    start = win.pos()
    with qtbot.waitSignal(win.position_committed, timeout=1000):
        qtbot.mousePress(win, Qt.MouseButton.LeftButton, pos=QPoint(20, 20))
        qtbot.mouseMove(win, pos=QPoint(65, 55))
        qtbot.mouseRelease(win, Qt.MouseButton.LeftButton, pos=QPoint(65, 55))

    qtbot.wait(80)
    assert opened == []
    assert win.pos() != start
    win.close()


def test_companion_window_context_menu_actions(qtbot: QtBot) -> None:
    machine = MascotStateMachine()
    win = CompanionWindow(machine, CompanionSettings())
    qtbot.addWidget(win)

    labels = [a.text() for a in win.context_menu.actions() if not a.isSeparator()]
    assert labels == [
        "Open Quick Chat",
        "Open Full Chat",
        "Settings",
        "Hide Companion",
        "Exit NEXA",
    ]
    win.close()
