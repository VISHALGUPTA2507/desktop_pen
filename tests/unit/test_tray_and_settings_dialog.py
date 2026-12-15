"""Unit tests for TrayManager and CompanionSettingsDialog."""

from __future__ import annotations

from pytestqt.qtbot import QtBot

from nexa.ui.companion.settings import CompanionSettings
from nexa.ui.companion.settings_dialog import CompanionSettingsDialog
from nexa.ui.companion.tray import TrayManager, create_nexa_tray_icon


def test_tray_icon_and_manager_actions(qtbot: QtBot) -> None:
    icon = create_nexa_tray_icon()
    assert not icon.isNull()

    tray = TrayManager(companion_visible=True)
    labels = [a.text() for a in tray.menu.actions() if not a.isSeparator()]
    assert labels == [
        "Open Quick Chat",
        "Open Full Chat",
        "Hide Companion",
        "Settings",
        "Quit NEXA",
    ]

    tray.set_companion_visible(False)
    assert tray.action_toggle_companion.text() == "Show Companion"

    with qtbot.waitSignal(tray.quit_requested, timeout=1000):
        tray.action_quit.trigger()

    tray.close()


def test_settings_dialog_updates_and_emits_settings(qtbot: QtBot) -> None:
    initial = CompanionSettings(
        character_size=96,
        animations_enabled=True,
        always_on_top=True,
        minimize_to_tray=True,
        position_x=120,
        position_y=140,
    )
    dialog = CompanionSettingsDialog(initial)
    qtbot.addWidget(dialog)

    dialog.size_slider.setValue(128)
    dialog.animations_checkbox.setChecked(False)
    dialog.always_on_top_checkbox.setChecked(False)
    dialog.minimize_to_tray_checkbox.setChecked(False)

    with qtbot.waitSignal(dialog.settings_applied, timeout=1000) as blocker:
        dialog.save_button.click()

    updated = blocker.args[0]
    assert updated.character_size == 128
    assert updated.animations_enabled is False
    assert updated.always_on_top is False
    assert updated.minimize_to_tray is False
    assert updated.position_x == 120
    assert updated.position_y == 140
