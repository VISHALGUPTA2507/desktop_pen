"""Stage 6.3 tests for controlled Windows mouse clicks, bounds checks, and Level 2 dialog."""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from pytestqt.qtbot import QtBot

from nexa.ai.base import AIHealthStatus, AIStreamChunk
from nexa.ai.context_builder import ContextBuilder
from nexa.ai.manager import ProviderManager
from nexa.automation.coordinator import AutomationCoordinator
from nexa.automation.input_control import (
    _INPUT,
    ForegroundWindowInfo,
    WindowsInputController,
    _pixel_to_absolute,
    default_send_mouse_click,
)
from nexa.automation.intent_router import IntentRouter
from nexa.automation.models import ActionRequest, ActionTier, ApprovalStatus, ExecutionStatus
from nexa.core.chat_controller import ChatController
from nexa.core.config import AIConfig, AppConfig, default_allowed_apps
from nexa.core.exceptions import AutomationError, PermissionDeniedError, ValidationError
from nexa.security.permissions import PermissionGate
from nexa.storage.db import DatabaseManager
from nexa.storage.repositories import AuditLogRepository, ConversationRepository
from nexa.ui.automation_dialog import AutomationConfirmationDialog
from nexa.ui.automation_turn import AutomationTurnHelper


def _notepad_fg(
    *,
    hwnd: int = 303,
    process_name: str = "notepad.exe",
    title: str = "Notes.txt - Notepad",
    is_elevated: bool = False,
    is_password_focused: bool = False,
    window_rect: tuple[int, int, int, int] = (100, 100, 900, 700),
) -> ForegroundWindowInfo:
    return ForegroundWindowInfo(
        hwnd=hwnd,
        pid=5151,
        process_name=process_name,
        title=title,
        is_elevated=is_elevated,
        is_password_focused=is_password_focused,
        window_rect=window_rect,
    )


def test_ctypes_send_mouse_click_sequences_and_screen_scaling(monkeypatch: object) -> None:
    assert _pixel_to_absolute(0, 0, (0, 0, 1920, 1080)) == (0, 0)
    assert _pixel_to_absolute(1919, 1079, (0, 0, 1920, 1080)) == (65535, 65535)

    captured_batches: list[list[tuple[int, int, int, int]]] = []

    def _fake_send_array(events: list[_INPUT]) -> int:
        captured_batches.append(
            [(int(ev.type), int(ev.mi.dx), int(ev.mi.dy), int(ev.mi.dwFlags)) for ev in events]
        )
        return len(events)

    import nexa.automation.input_control as ic

    monkeypatch.setattr(ic, "_send_input_array", _fake_send_array)  # type: ignore[attr-defined]

    assert default_send_mouse_click(500, 400, "left", screen_bounds=(0, 0, 1920, 1080)) == 3
    assert [row[0] for row in captured_batches[0]] == [0, 0, 0]
    assert [row[3] for row in captured_batches[0]] == [0xC001, 0xC002, 0xC004]

    assert default_send_mouse_click(500, 400, "right", screen_bounds=(0, 0, 1920, 1080)) == 3
    assert [row[3] for row in captured_batches[1]] == [0xC001, 0xC008, 0xC010]

    assert default_send_mouse_click(500, 400, "double", screen_bounds=(0, 0, 1920, 1080)) == 5
    assert [row[3] for row in captured_batches[2]] == [0xC001, 0xC002, 0xC004, 0xC002, 0xC004]

    # Verify Win32 GetWindowRect fallback inspects hwnd cleanly
    if sys.platform == "win32":
        fake_user32 = SimpleNamespace(
            GetWindowRect=lambda _h, _r: False,
            GetSystemMetrics=lambda idx: 1280 if idx in {0, 78} else (720 if idx in {1, 79} else 0),
        )
        monkeypatch.setattr(ic.ctypes, "windll", SimpleNamespace(user32=fake_user32))  # type: ignore[attr-defined]
        assert ic._read_window_rect(123) == (0, 0, 0, 0)
        assert ic.default_get_screen_bounds() == (0, 0, 1280, 720)


def test_mouse_click_valid_and_security_boundary_rejections() -> None:
    clicks: list[tuple[int, int, str]] = []
    fg_state = [_notepad_fg()]

    ctrl = WindowsInputController(
        default_allowed_apps(),
        allowed_input_apps=("notepad",),
        foreground_inspector=lambda: fg_state[0],
        mouse_sender=lambda x, y, btn: clicks.append((x, y, btn)) or 3,
        screen_bounds_getter=lambda: (0, 0, 1920, 1080),
    )

    # Unconfirmed click blocked
    with pytest.raises(PermissionDeniedError):
        ctrl.click_mouse(250, 250, app_name="notepad", user_confirmed=False)
    assert clicks == []

    # Valid left, right, and double clicks inside Notepad window (100, 100, 900, 700)
    res_l = ctrl.click_mouse(250, 250, app_name="notepad", button="left", user_confirmed=True)
    res_r = ctrl.click_mouse(300, 350, app_name="notepad", button="right", user_confirmed=True)
    res_d = ctrl.click_mouse(400, 450, app_name="notepad", button="DOUBLE", user_confirmed=True)
    assert res_l["button"] == "left"
    assert res_r["button"] == "right"
    assert res_d["button"] == "double"
    assert clicks == [(250, 250, "left"), (300, 350, "right"), (400, 450, "double")]

    # Negative, off-screen, and out-of-window coordinates rejected (0 extra clicks)
    with pytest.raises(ValidationError):
        ctrl.click_mouse(-5, 200, app_name="notepad", user_confirmed=True)
    with pytest.raises(PermissionDeniedError, match="screen bounds"):
        ctrl.click_mouse(2200, 500, app_name="notepad", user_confirmed=True)
    for bad_x, bad_y in ((50, 200), (900, 200), (200, 99), (200, 700), (1500, 900)):
        with pytest.raises(PermissionDeniedError, match="window boundaries"):
            ctrl.click_mouse(bad_x, bad_y, app_name="notepad", user_confirmed=True)

    # Invalid window rect fails closed
    fg_state[0] = _notepad_fg(window_rect=(0, 0, 0, 0))
    with pytest.raises(AutomationError, match="window boundaries"):
        ctrl.click_mouse(250, 250, app_name="notepad", user_confirmed=True)

    # Unapproved app name & wrong foreground application rejected
    fg_state[0] = _notepad_fg()
    with pytest.raises(PermissionDeniedError, match="not approved"):
        ctrl.click_mouse(250, 250, app_name="chrome", user_confirmed=True)
    fg_state[0] = _notepad_fg(process_name="chrome.exe", title="Chrome")
    with pytest.raises(PermissionDeniedError, match="chrome.exe"):
        ctrl.click_mouse(250, 250, app_name="notepad", user_confirmed=True)

    # Elevated or password-focused windows rejected
    fg_state[0] = _notepad_fg(is_elevated=True)
    with pytest.raises(PermissionDeniedError, match="elevated"):
        ctrl.click_mouse(250, 250, app_name="notepad", user_confirmed=True)
    fg_state[0] = _notepad_fg(is_password_focused=True)
    with pytest.raises(PermissionDeniedError, match="password"):
        ctrl.click_mouse(250, 250, app_name="notepad", user_confirmed=True)
    assert len(clicks) == 3


def test_mouse_click_focus_change_cancellation_and_no_duplicate_execution(
    tmp_path: Path,
) -> None:
    clicks: list[tuple[int, int, str]] = []
    probes = iter([_notepad_fg(hwnd=303), _notepad_fg(hwnd=404)])
    ctrl_focus = WindowsInputController(
        default_allowed_apps(),
        foreground_inspector=lambda: next(probes),
        mouse_sender=lambda x, y, btn: clicks.append((x, y, btn)) or 3,
        screen_bounds_getter=lambda: (0, 0, 1920, 1080),
    )
    with pytest.raises(AutomationError, match="focus changed"):
        ctrl_focus.click_mouse(250, 250, app_name="notepad", user_confirmed=True)
    assert clicks == []

    cfg = AppConfig(data_dir=tmp_path)
    db = DatabaseManager(cfg.storage.db_path)
    db.initialize()
    try:
        audit_repo = AuditLogRepository(db)
        fake_input = WindowsInputController(
            cfg.automation.allowed_apps,
            allowed_input_apps=cfg.automation.allowed_input_apps,
            foreground_inspector=lambda: _notepad_fg(hwnd=303),
            mouse_sender=lambda x, y, btn: clicks.append((x, y, btn)) or 3,
            screen_bounds_getter=lambda: (0, 0, 1920, 1080),
        )
        coord = AutomationCoordinator(
            cfg.automation,
            PermissionGate(allow_system_actions=False),
            audit_repo,
            input_controller=fake_input,
        )

        # Cancelled via event -> never clicks
        cancel_ev = threading.Event()
        cancel_ev.set()
        cancelled = coord.execute_request(
            ActionRequest(
                action_name="click_mouse",
                target="notepad",
                params={"x": 250, "y": 250, "app_name": "notepad"},
            ),
            user_confirmed=True,
            cancel_event=cancel_ev,
        )
        assert cancelled.execution_status == ExecutionStatus.CANCELLED
        assert clicks == []

        # Confirmed runs once, duplicate action_id blocked without clicking again
        req = ActionRequest(
            action_name="click_mouse",
            target="notepad",
            params={"x": 250, "y": 250, "app_name": "notepad", "button": "double"},
        )
        denied = coord.execute_request(req, user_confirmed=False)
        assert denied.execution_status == ExecutionStatus.REJECTED
        assert denied.approval_status == ApprovalStatus.DENIED
        assert clicks == []

        ok = coord.execute_request(req, user_confirmed=True)
        assert ok.execution_status == ExecutionStatus.SUCCESS
        assert clicks == [(250, 250, "double")]

        dup = coord.execute_request(req, user_confirmed=True)
        assert dup.execution_status == ExecutionStatus.DUPLICATE
        assert clicks == [(250, 250, "double")]
        assert audit_repo.list_recent(limit=5)[0].action_name == "click_mouse"
    finally:
        db.close()


def test_mouse_confirmation_dialog_escaped_and_cancelled_confirm_never_clicks(
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    req = ActionRequest(
        action_name="click_mouse",
        target="notepad",
        params={"x": 300, "y": 350, "app_name": "<b>notepad</b>", "button": "right"},
    )
    dlg = AutomationConfirmationDialog(req, ActionTier.CONFIRM)
    qtbot.addWidget(dlg)
    assert dlg.cancel_button.isDefault() is True
    assert "&lt;b&gt;notepad&lt;/b&gt;" in dlg.target_label.text()
    assert "(300, 350)" in dlg.target_label.text()
    assert "right" in dlg.target_label.text()

    class _ClickProvider:
        provider_name = "dummy"

        def health_check(self, model: str) -> AIHealthStatus:
            return AIHealthStatus(True, "dummy", model, True, "OK")

        def list_models(self) -> list[str]:
            return ["qwen2.5:1.5b"]

        def chat(self, messages, options, cancel_event=None) -> str:
            return (
                '{"intent":"click_mouse",'
                '"arguments":{"x":250,"y":250,"app_name":"notepad","button":"left"},'
                '"confidence":0.99}'
            )

        def chat_stream(self, messages, options, cancel_event=None):
            yield AIStreamChunk(content="ok", done=True)

    cfg = AppConfig(data_dir=tmp_path, ai=AIConfig(provider_name="dummy"))
    db = DatabaseManager(cfg.storage.db_path)
    db.initialize()
    try:
        conv_repo = ConversationRepository(db)
        conv = conv_repo.create_conversation("Stage 6.3", cfg.ai.model)
        mgr = ProviderManager(default_provider="dummy")
        mgr.register(_ClickProvider(), set_active=True)
        gate = PermissionGate(allow_system_actions=False)
        clicks: list[tuple[int, int, str]] = []
        fake_input = WindowsInputController(
            cfg.automation.allowed_apps,
            foreground_inspector=lambda: _notepad_fg(hwnd=303),
            mouse_sender=lambda x, y, btn: clicks.append((x, y, btn)) or 3,
            screen_bounds_getter=lambda: (0, 0, 1920, 1080),
        )
        coord = AutomationCoordinator(
            cfg.automation,
            gate,
            AuditLogRepository(db),
            input_controller=fake_input,
        )
        router = IntentRouter(mgr, cfg.ai, cfg.automation, gate)
        controller = ChatController(
            mgr,
            conv_repo,
            ContextBuilder(),
            cfg.ai,
            intent_router=router,
            automation_coordinator=coord,
        )

        # Cancelled confirmation must NEVER execute mouse click
        helper = AutomationTurnHelper(controller, confirm_callback=lambda _r, _t: False)
        replies: list[tuple[int, str, bool]] = []
        helper.assistant_reply_ready.connect(lambda cid, msg, err: replies.append((cid, msg, err)))
        ev = threading.Event()
        helper.start_turn(conv.id, "Click inside notepad at 250 250", cancel_event=ev)
        qtbot.waitUntil(lambda: len(replies) == 1 and not helper.is_running, timeout=3000)
        assert clicks == []
        assert "not approved" in replies[0][1].lower()
        helper.shutdown()
    finally:
        db.close()
