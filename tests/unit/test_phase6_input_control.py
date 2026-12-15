"""Stage 6.2 unit tests for WindowsInputController, SendInput guards, and Level 2 flow."""

from __future__ import annotations

import ctypes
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
    _check_password_focus,
    _check_pid_elevated,
    default_send_hotkey,
    default_send_unicode_text,
    default_send_virtual_key,
)
from nexa.automation.intent_router import IntentRouter
from nexa.automation.models import ActionRequest, ActionTier, ApprovalStatus, ExecutionStatus
from nexa.core.chat_controller import ChatController
from nexa.core.config import AIConfig, AppConfig, default_allowed_apps
from nexa.core.exceptions import AutomationError, PermissionDeniedError
from nexa.security.permissions import PermissionGate
from nexa.storage.db import DatabaseManager
from nexa.storage.repositories import AuditLogRepository, ConversationRepository
from nexa.ui.automation_dialog import AutomationConfirmationDialog
from nexa.ui.automation_turn import AutomationTurnHelper


def _notepad_fg(
    *,
    hwnd: int = 101,
    pid: int = 4242,
    process_name: str = "notepad.exe",
    title: str = "Untitled - Notepad",
    is_elevated: bool = False,
    is_password_focused: bool = False,
) -> ForegroundWindowInfo:
    return ForegroundWindowInfo(
        hwnd=hwnd,
        pid=pid,
        process_name=process_name,
        title=title,
        is_elevated=is_elevated,
        is_password_focused=is_password_focused,
    )


def test_ctypes_sendinput_event_construction_and_win32_guards(monkeypatch: object) -> None:
    if sys.platform == "win32" and ctypes.sizeof(ctypes.c_void_p) == 8:
        assert ctypes.sizeof(_INPUT) == 40

    captured_batches: list[list[tuple[int, int, int, int]]] = []

    def _fake_send_array(events: list[_INPUT]) -> int:
        captured_batches.append(
            [(int(ev.type), int(ev.ki.wVk), int(ev.ki.wScan), int(ev.ki.dwFlags)) for ev in events]
        )
        return len(events)

    import nexa.automation.input_control as ic

    monkeypatch.setattr(ic, "_send_input_array", _fake_send_array)  # type: ignore[attr-defined]

    assert default_send_unicode_text("Hi") == 4
    assert captured_batches[0] == [
        (1, 0, ord("H"), 0x0004),
        (1, 0, ord("H"), 0x0006),
        (1, 0, ord("i"), 0x0004),
        (1, 0, ord("i"), 0x0006),
    ]

    assert default_send_virtual_key("delete") == 2
    assert captured_batches[1] == [
        (1, 0x2E, 0, 0x0001),
        (1, 0x2E, 0, 0x0003),
    ]

    assert default_send_hotkey("ctrl+s") == 4
    assert captured_batches[2] == [
        (1, 0x11, 0, 0),
        (1, 0x53, 0, 0),
        (1, 0x53, 0, 0x0002),
        (1, 0x11, 0, 0x0002),
    ]

    # Title/process security guards detect password prompts fail-closed
    assert _check_password_focus(0, "Sign in to Account", "notepad.exe") is True
    assert _check_password_focus(0, "Prompt", "consent.exe") is True

    # Elevation probe fails closed when OpenProcess is denied (UIPI / elevated)
    if sys.platform == "win32":
        fake_kernel32 = SimpleNamespace(OpenProcess=lambda *_a: 0)
        fake_windll = SimpleNamespace(kernel32=fake_kernel32, advapi32=SimpleNamespace())
        monkeypatch.setattr(ic.ctypes, "windll", fake_windll)  # type: ignore[attr-defined]
        elevated, err = _check_pid_elevated(9999)
        assert elevated is True
        assert err is not None


def test_notepad_typing_keys_hotkeys_and_security_rejections() -> None:
    typed: list[str] = []
    keys: list[str] = []
    hotkeys: list[str] = []
    fg_state = [_notepad_fg()]

    ctrl = WindowsInputController(
        default_allowed_apps(),
        allowed_input_apps=("notepad",),
        max_input_chars=100,
        foreground_inspector=lambda: fg_state[0],
        text_sender=lambda chunk: typed.append(chunk) or len(chunk),
        key_sender=lambda k: keys.append(k) or 1,
        hotkey_sender=lambda combo: hotkeys.append(combo) or 1,
        chunk_size=5,
    )

    # Requires explicit Level 2 confirmation even on direct controller calls
    with pytest.raises(PermissionDeniedError):
        ctrl.type_text("Hello Notepad", user_confirmed=False)
    with pytest.raises(PermissionDeniedError):
        ctrl.press_key("enter", user_confirmed=False)
    with pytest.raises(PermissionDeniedError):
        ctrl.send_hotkey("ctrl+s", user_confirmed=False)
    assert typed == [] and keys == [] and hotkeys == []

    # Successful Notepad execution
    res_type = ctrl.type_text("Hello Notepad", app_name="notepad", user_confirmed=True)
    assert res_type["chars_typed"] == 13
    assert typed == ["Hello", " Note", "pad"]

    res_key = ctrl.press_key("Return", repeat=2, user_confirmed=True)
    assert res_key["key"] == "enter"
    assert keys == ["enter", "enter"]

    res_hk = ctrl.send_hotkey("Control + S", user_confirmed=True)
    assert res_hk["keys"] == "ctrl+s"
    assert hotkeys == ["ctrl+s"]

    # Wrong foreground application rejected
    fg_state[0] = _notepad_fg(process_name="chrome.exe", title="Google Chrome")
    with pytest.raises(PermissionDeniedError, match="chrome.exe"):
        ctrl.type_text("Hello", user_confirmed=True)

    # No active foreground window rejected
    fg_state[0] = _notepad_fg(hwnd=0, process_name="", title="")
    with pytest.raises(AutomationError, match="No active desktop window"):
        ctrl.type_text("Hello", user_confirmed=True)

    # Elevated window rejected
    fg_state[0] = _notepad_fg(is_elevated=True)
    with pytest.raises(PermissionDeniedError, match="elevated"):
        ctrl.type_text("Hello", user_confirmed=True)

    # Password field rejected
    fg_state[0] = _notepad_fg(is_password_focused=True)
    with pytest.raises(PermissionDeniedError, match="password"):
        ctrl.type_text("Hello", user_confirmed=True)


def test_focus_loss_cancellation_timeout_and_no_duplicate_execution(tmp_path: Path) -> None:
    typed_chunks: list[str] = []
    probes = iter(
        [
            _notepad_fg(hwnd=101),  # initial verification
            _notepad_fg(hwnd=101),  # chunk 1
            _notepad_fg(hwnd=202, process_name="chrome.exe", title="Other"),  # focus switched!
        ]
    )
    ctrl_focus = WindowsInputController(
        default_allowed_apps(),
        foreground_inspector=lambda: next(probes),
        text_sender=lambda chunk: typed_chunks.append(chunk) or len(chunk),
        chunk_size=5,
    )
    with pytest.raises(PermissionDeniedError):
        ctrl_focus.type_text("HelloWorld", user_confirmed=True)
    assert typed_chunks == ["Hello"]

    # Same-app HWND switch mid-typing also aborts cleanly
    same_app_probes = iter([_notepad_fg(hwnd=101), _notepad_fg(hwnd=101), _notepad_fg(hwnd=999)])
    typed_chunks.clear()
    ctrl_hwnd = WindowsInputController(
        default_allowed_apps(),
        foreground_inspector=lambda: next(same_app_probes),
        text_sender=lambda chunk: typed_chunks.append(chunk) or len(chunk),
        chunk_size=5,
    )
    with pytest.raises(AutomationError, match="focus changed"):
        ctrl_hwnd.type_text("HelloWorld", user_confirmed=True)
    assert typed_chunks == ["Hello"]

    # Coordinator integration: confirmation, cancellation, timeout, audit log & no duplicates
    cfg = AppConfig(data_dir=tmp_path)
    db = DatabaseManager(cfg.storage.db_path)
    db.initialize()
    try:
        audit_repo = AuditLogRepository(db)
        sent: list[str] = []
        cancel_ev = threading.Event()

        def _slow_or_cancel_sender(chunk: str) -> int:
            sent.append(chunk)
            return len(chunk)

        fake_input = WindowsInputController(
            cfg.automation.allowed_apps,
            allowed_input_apps=cfg.automation.allowed_input_apps,
            max_input_chars=cfg.automation.max_input_chars,
            foreground_inspector=lambda: _notepad_fg(hwnd=101),
            text_sender=_slow_or_cancel_sender,
            chunk_size=4,
            chunk_delay_seconds=0.08,
        )
        coord = AutomationCoordinator(
            automation_config=cfg.automation,
            permission_gate=PermissionGate(allow_system_actions=False),
            audit_repository=audit_repo,
            input_controller=fake_input,
        )

        # Unconfirmed rejected
        req = ActionRequest(
            action_name="type_text",
            target="notepad",
            params={"text": "HelloWorld!", "app_name": "notepad"},
        )
        denied = coord.execute_request(req, user_confirmed=False)
        assert denied.execution_status == ExecutionStatus.REJECTED
        assert denied.approval_status == ApprovalStatus.DENIED
        assert sent == []

        # Timeout enforced during slow chunked typing
        timed_out = coord.execute_request(
            ActionRequest(
                action_name="type_text",
                target="notepad",
                params={"text": "ABCDEFGHIJKLMNOP", "app_name": "notepad"},
            ),
            user_confirmed=True,
            timeout_seconds=0.05,
        )
        assert timed_out.execution_status == ExecutionStatus.TIMEOUT

        # Cancellation enforced before execution
        cancel_ev.set()
        cancelled = coord.execute_request(
            ActionRequest(
                action_name="press_key",
                target="enter",
                params={"key": "enter", "app_name": "notepad"},
            ),
            user_confirmed=True,
            cancel_event=cancel_ev,
        )
        assert cancelled.execution_status == ExecutionStatus.CANCELLED

        # Confirmed execution succeeds once and blocks duplicate re-execution of same action_id
        sent.clear()
        once_req = ActionRequest(
            action_name="type_text",
            target="notepad",
            params={"text": "Hi!", "app_name": "notepad"},
        )
        ok = coord.execute_request(once_req, user_confirmed=True)
        assert ok.execution_status == ExecutionStatus.SUCCESS
        assert sent == ["Hi!"]

        dup = coord.execute_request(once_req, user_confirmed=True)
        assert dup.execution_status == ExecutionStatus.DUPLICATE
        assert sent == ["Hi!"]

        # Verify sensitive typed text is NOT written to audit target column
        recent = audit_repo.list_recent(limit=5)
        assert all("Hi!" not in row.target for row in recent)
    finally:
        db.close()


def test_confirmation_dialog_html_escapes_and_qthread_turn_respects_approval(
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    req = ActionRequest(
        action_name="type_text",
        target="notepad",
        params={"text": "<script>alert(1)</script> hello", "app_name": "notepad"},
    )
    dlg = AutomationConfirmationDialog(req, ActionTier.CONFIRM)
    qtbot.addWidget(dlg)
    assert dlg.cancel_button.isDefault() is True
    assert "&lt;script&gt;" in dlg.target_label.text()
    assert "<script>" not in dlg.target_label.text()
    dlg.close()

    # Off-thread AutomationTurnHelper executes Stage 6 type_text only after confirmation
    class _DummyProvider:
        provider_name = "dummy"

        def health_check(self, model: str) -> AIHealthStatus:
            return AIHealthStatus(True, "dummy", model, True, "OK")

        def list_models(self) -> list[str]:
            return ["qwen2.5:1.5b"]

        def chat(self, messages, options, cancel_event=None) -> str:
            return '{"intent":"type_text","arguments":{"text":"Hello"},"confidence":0.99}'

        def chat_stream(self, messages, options, cancel_event=None):
            yield AIStreamChunk(content="ok", done=True)

    cfg = AppConfig(data_dir=tmp_path, ai=AIConfig(provider_name="dummy"))
    db = DatabaseManager(cfg.storage.db_path)
    db.initialize()
    try:
        conv_repo = ConversationRepository(db)
        conv = conv_repo.create_conversation("Stage 6.2", cfg.ai.model)
        mgr = ProviderManager(default_provider="dummy")
        mgr.register(_DummyProvider(), set_active=True)
        gate = PermissionGate(allow_system_actions=False)
        typed: list[str] = []
        fake_input = WindowsInputController(
            cfg.automation.allowed_apps,
            foreground_inspector=lambda: _notepad_fg(),
            text_sender=lambda s: typed.append(s) or len(s),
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
        helper = AutomationTurnHelper(
            controller,
            confirm_callback=lambda _r, _t: True,
        )
        replies: list[tuple[int, str, bool]] = []
        helper.assistant_reply_ready.connect(lambda cid, msg, err: replies.append((cid, msg, err)))
        ev = threading.Event()
        helper.start_turn(conv.id, "Please put Hello in notepad", cancel_event=ev)
        qtbot.waitUntil(lambda: len(replies) == 1 and not helper.is_running, timeout=3000)
        assert typed == ["Hello"]
        assert "Typed 5 characters" in replies[0][1]
        assert replies[0][2] is False
        helper.shutdown()
        helper.deleteLater()
    finally:
        db.close()


def test_paced_unicode_sender_emits_individual_character_batches(monkeypatch: object) -> None:
    import nexa.automation.input_control as ic

    batches: list[list[tuple[int, int, int]]] = []

    def _fake_send(events: list[_INPUT]) -> int:
        batches.append([(int(ev.type), int(ev.ki.wScan), int(ev.ki.dwFlags)) for ev in events])
        return len(events)

    monkeypatch.setattr(ic, "_release_stuck_modifiers", lambda: None)  # type: ignore[attr-defined]
    monkeypatch.setattr(ic, "_send_input_array", _fake_send)  # type: ignore[attr-defined]
    sent = ic.default_send_unicode_text_paced("Ab", char_delay_seconds=0.0, key_hold_seconds=0.0)
    assert sent == 4
    # Each character must emit KEYDOWN+KEYUP atomically in one SendInput call to prevent key-repeat.
    assert batches == [
        [(1, ord("A"), 0x0004), (1, ord("A"), 0x0006)],
        [(1, ord("b"), 0x0004), (1, ord("b"), 0x0006)],
    ]


def test_input_controller_rejects_empty_process_name_even_if_title_matches_notepad(
    tmp_path: Path,
) -> None:
    cfg = AppConfig(data_dir=tmp_path)
    sent: list[str] = []
    controller = WindowsInputController(
        cfg.automation.allowed_apps,
        foreground_inspector=lambda: ForegroundWindowInfo(
            hwnd=777,
            pid=999,
            process_name="",
            title="Online Notepad - Untrusted Browser Tab",
            is_elevated=False,
            is_password_focused=False,
            window_rect=(0, 0, 800, 600),
        ),
        text_sender=lambda chunk: sent.append(chunk) or len(chunk),
    )
    with pytest.raises(PermissionDeniedError, match="Unable to verify foreground process name"):
        controller.type_text("hello", app_name="notepad", user_confirmed=True)
    assert sent == []


def test_coordinator_timeout_propagates_to_handler_even_with_external_cancel_event(
    tmp_path: Path,
) -> None:
    cfg = AppConfig(data_dir=tmp_path)
    db = DatabaseManager(cfg.storage.db_path)
    db.initialize()
    try:
        sent_chunks: list[str] = []
        cancel_seen = threading.Event()
        worker_finished = threading.Event()
        external_cancel = threading.Event()

        class _SlowCancelAwareInput(WindowsInputController):
            def type_text(
                self,
                text: str,
                *,
                app_name: str | None = None,
                user_confirmed: bool = False,
                cancel_event: threading.Event | None = None,
            ) -> dict[str, object]:
                try:
                    sent_chunks.append("chunk1")
                    if cancel_event is not None and cancel_event.wait(timeout=1.0):
                        cancel_seen.set()
                        raise InterruptedError("Timeout signalled worker cancellation.")
                    sent_chunks.append("chunk2_should_not_run")
                    return {"message": "done"}
                finally:
                    worker_finished.set()

        fake_input = _SlowCancelAwareInput(
            cfg.automation.allowed_apps,
            foreground_inspector=lambda: _notepad_fg(),
        )
        coord = AutomationCoordinator(
            cfg.automation,
            PermissionGate(allow_system_actions=False),
            AuditLogRepository(db),
            input_controller=fake_input,
        )
        req = ActionRequest(
            action_name="type_text",
            target="notepad",
            params={"text": "Hello timeout check", "app_name": "notepad"},
        )
        result = coord.execute_request(
            req,
            user_confirmed=True,
            cancel_event=external_cancel,
            timeout_seconds=0.08,
        )
        assert result.execution_status == ExecutionStatus.TIMEOUT
        assert worker_finished.wait(timeout=1.0) is True
        assert cancel_seen.is_set() is True
        assert sent_chunks == ["chunk1"]
        assert external_cancel.is_set() is False
    finally:
        db.close()
