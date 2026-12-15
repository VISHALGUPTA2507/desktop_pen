"""Unit tests for CompanionSettingsStore, screen clamping, and SingleInstanceGuard."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QPoint, QRect
from pytestqt.qtbot import QtBot

from nexa.ui.companion.settings import (
    MAX_CHARACTER_SIZE,
    MIN_CHARACTER_SIZE,
    CompanionSettings,
    CompanionSettingsStore,
    clamp_point_to_rect,
    clamp_position_to_screens,
)
from nexa.ui.companion.single_instance import SingleInstanceGuard


def test_companion_settings_store_persists_and_clamps_size(tmp_path: Path) -> None:
    store = CompanionSettingsStore(tmp_path / "companion.ini")
    initial = store.load()
    assert initial.character_size == 96
    assert initial.animations_enabled is True
    assert initial.always_on_top is True
    assert initial.minimize_to_tray is True

    updated = CompanionSettings(
        character_size=999,
        animations_enabled=False,
        always_on_top=False,
        minimize_to_tray=False,
        companion_visible=False,
        position_x=320,
        position_y=240,
    )
    assert updated.character_size == MAX_CHARACTER_SIZE
    store.save(updated)

    reloaded = store.load()
    assert reloaded == updated

    too_small = CompanionSettings(character_size=10)
    assert too_small.character_size == MIN_CHARACTER_SIZE


def test_clamp_point_to_rect_keeps_widget_inside_bounds() -> None:
    bounds = QRect(0, 0, 1920, 1040)
    assert clamp_point_to_rect(QPoint(-50, -20), 96, 96, bounds) == QPoint(0, 0)
    assert clamp_point_to_rect(QPoint(5000, 4000), 96, 96, bounds) == QPoint(1824, 944)


def test_clamp_position_to_screens_returns_valid_point(qtbot: QtBot) -> None:
    pos = clamp_position_to_screens(None, None, 96, 96)
    assert pos.x() >= 0
    assert pos.y() >= 0

    offscreen = clamp_position_to_screens(-5000, -5000, 96, 96)
    assert offscreen.x() >= 0
    assert offscreen.y() >= 0


def test_single_instance_guard_detects_existing_instance(qtbot: QtBot) -> None:
    socket_name = "nexa-test-single-instance-socket"
    primary = SingleInstanceGuard(server_name=socket_name)
    secondary = SingleInstanceGuard(server_name=socket_name)

    try:
        assert primary.try_acquire() is True
        with qtbot.waitSignal(primary.activation_requested, timeout=1500):
            assert secondary.try_acquire() is False
    finally:
        secondary.close()
        primary.close()
