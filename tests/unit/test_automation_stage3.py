"""Stage 3 unit and headless UI tests for Windows app control and system monitoring."""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QRect
from pytestqt.qtbot import QtBot

from nexa.ai.context_builder import ContextBuilder
from nexa.ai.manager import ProviderManager
from nexa.automation.app_control import WindowHandleInfo, WindowsAppController
from nexa.automation.coordinator import AutomationCoordinator
from nexa.automation.intent_router import IntentRouter
from nexa.automation.models import (
    ActionRequest,
    ActionTier,
    ApprovalStatus,
    ExecutionStatus,
)
from nexa.automation.system_service import WindowsSystemService
from nexa.core.chat_controller import ChatController
from nexa.core.config import AppAllowlistEntry, AppConfig, AutomationConfig, default_allowed_apps
from nexa.core.exceptions import ActionValidationError, AutomationError, PermissionDeniedError
from nexa.security.permissions import PermissionGate
from nexa.storage.db import DatabaseManager
from nexa.storage.repositories import AuditLogRepository, ConversationRepository
from nexa.ui.automation_dialog import AutomationConfirmationDialog
from nexa.ui.automation_turn import ScreenshotCaptureBridge
from nexa.ui.companion.coordinator import CompanionCoordinator
from nexa.ui.companion.quick_chat_popup import QuickChatPopup
from nexa.ui.companion.state_machine import CompanionState, MascotStateMachine
from nexa.ui.main_window import MainWindow
from nexa.voice.base import RecordedAudio
from tests.conftest import FakeAIProvider


class _RecordingVoiceManager:
    """Minimal VoiceManager double verifying Piper TTS spoken feedback without speakers."""

    def __init__(self, *, muted: bool = False) -> None:
        self.is_muted = muted
        self.is_recording = False
        self.is_speaking = False
        self.spoken_sentences: list[str] = []
        self._on_finished = None

    def set_muted(self, muted: bool) -> None:
        self.is_muted = muted

    def begin_speech_session(self, *, on_error=None, on_finished=None) -> None:
        self.is_speaking = True
        self._on_finished = on_finished

    def enqueue_speech_sentence(self, text: str) -> None:
        self.spoken_sentences.append(text)

    def finish_speech_session(self) -> None:
        self.is_speaking = False
        if self._on_finished is not None:
            self._on_finished()

    def stop_speaking(self) -> None:
        self.is_speaking = False

    def cancel_recording(self) -> None:
        self.is_recording = False

    def start_recording(self, *, on_level=None, on_max_duration=None) -> None:
        self.is_recording = True

    def stop_recording(self) -> RecordedAudio | None:
        self.is_recording = False
        return None

    def shutdown(self) -> None:
        self.stop_speaking()


def test_app_control_allowlist_launch_detect_switch_and_safe_close(tmp_path: Path) -> None:
    launched: list[tuple[Path, Sequence[str]]] = []
    focused_hwnds: list[int] = []
    closed_hwnds: list[int] = []

    fake_notepad = tmp_path / "notepad.exe"
    fake_notepad.write_text("", encoding="utf-8")

    def _resolve(entry: AppAllowlistEntry) -> Path | None:
        return fake_notepad if entry.key == "notepad" else None

    def _spawn(exe: Path, args: Sequence[str]) -> int:
        launched.append((exe, args))
        return 4321

    windows = [
        WindowHandleInfo(
            hwnd=101, pid=4321, process_name="notepad.exe", title="Untitled - Notepad"
        ),
        WindowHandleInfo(
            hwnd=202,
            pid=9988,
            process_name="ApplicationFrameHost.exe",
            title="Calculator",
        ),
    ]
    apps = WindowsAppController(
        default_allowed_apps(),
        executable_resolver=_resolve,
        process_spawner=_spawn,
        window_enumerator=lambda: windows,
        process_enumerator=lambda: {4321: "notepad.exe", 9988: "ApplicationFrameHost.exe"},
        window_focuser=lambda hwnd: focused_hwnds.append(hwnd) or True,
        window_closer=lambda hwnd: closed_hwnds.append(hwnd) or True,
    )

    # Disallowed executable blocked cleanly
    with pytest.raises(PermissionDeniedError):
        apps.open_app("powershell.exe")

    # Unavailable configured app reported clearly
    with pytest.raises(AutomationError, match="unavailable"):
        apps.open_app("chrome")

    # Launch allowlisted app
    open_res = apps.open_app("notepad")
    assert open_res["pid"] == 4321
    assert launched == [(fake_notepad, ())]

    # Detection and listing (including UWP Calculator window match)
    assert apps.is_app_running("notepad") is True
    assert apps.is_app_running("calculator") is True
    assert apps.is_app_running("chrome") is False
    listed = apps.list_running_apps()
    running_keys = {item["app_key"] for item in listed["allowlisted"]}  # type: ignore[index]
    assert {"notepad", "calculator"} <= running_keys

    # Window switching uses EnumWindows HWND
    sw_res = apps.switch_app("notepad")
    assert sw_res["focused"] is True
    assert focused_hwnds == [101]

    # Safe close sends WM_CLOSE (allows Windows save confirmation for unsaved docs)
    close_res = apps.close_app("notepad")
    assert closed_hwnds == [101]
    assert "unsaved work" in str(close_res["message"]).lower()


def test_system_service_monitoring_volume_screenshot_and_lock(tmp_path: Path) -> None:
    volume_calls: list[int] = []
    lock_calls = 0

    def _set_vol(level: int) -> int:
        volume_calls.append(level)
        return level

    def _lock() -> bool:
        nonlocal lock_calls
        lock_calls += 1
        return True

    service = WindowsSystemService(
        screenshots_dir=tmp_path / "shots",
        cpu_percent_fn=lambda _i: 24.5,
        virtual_memory_fn=lambda: SimpleNamespace(
            total=8 * 1024**3,
            available=3.5 * 1024**3,
            percent=56.2,
        ),
        disk_usage_fn=lambda _root: SimpleNamespace(
            total=256 * 1024**3,
            used=156 * 1024**3,
            free=100 * 1024**3,
            percent=60.9,
        ),
        battery_fn=lambda: SimpleNamespace(percent=82.0, power_plugged=False, secsleft=5400),
        wlan_query_fn=lambda: (
            0,
            "    State                  : connected\n"
            "    SSID                   : HomeFiber\n"
            "    Signal                 : 88%\n",
            "",
        ),
        volume_setter_fn=_set_vol,
        screenshot_saver_fn=lambda dest: dest.write_bytes(b"PNGDATA") and dest or dest,
        workstation_locker_fn=_lock,
    )

    stats = service.get_system_stats("all")
    assert stats["cpu_percent"] == 24.5
    assert stats["ram_percent"] == 56.2
    assert stats["ram_total_gb"] == 8.0
    assert stats["ram_available_gb"] == 3.5

    disk = service.get_disk_space("C:")
    assert disk["drive"] == "C:\\"
    assert disk["free_gb"] == 100.0

    battery = service.get_battery_status()
    assert battery["present"] is True
    assert battery["percent"] == 82.0
    assert battery["power_plugged"] is False

    wifi = service.get_wifi_status()
    assert wifi["connected"] is True
    assert wifi["ssid"] == "HomeFiber"
    assert wifi["signal"] == "88%"

    # Volume validation & execution
    with pytest.raises(ActionValidationError):
        service.set_volume(101)
    with pytest.raises(ActionValidationError):
        service.set_volume(-5)
    vol_res = service.set_volume(45)
    assert vol_res["resulting_level"] == 45
    assert volume_calls == [45]

    # Screenshot path validation & saving inside approved folder
    with pytest.raises(ActionValidationError):
        service.take_screenshot("../escape.png")
    shot_res = service.take_screenshot("desktop_check")
    saved_path = Path(str(shot_res["path"]))
    assert saved_path.parent == (tmp_path / "shots").resolve()
    assert saved_path.name == "desktop_check.png"
    assert saved_path.is_file()

    # Workstation lock
    lock_res = service.lock_computer()
    assert lock_res["locked"] is True
    assert lock_calls == 1


def test_screenshot_bridge_and_missing_hardware_handling(qtbot: QtBot, tmp_path: Path) -> None:
    service = WindowsSystemService(
        screenshots_dir=tmp_path / "shots",
        battery_fn=lambda: None,
        wlan_query_fn=lambda: (1, "", "WLAN AutoConfig not running"),
        net_stats_fn=dict,
        volume_setter_fn=lambda _lvl: (_ for _ in ()).throw(
            AutomationError("No active speaker output device was found.")
        ),
        workstation_locker_fn=lambda: False,
    )
    assert service.get_battery_status()["present"] is False
    assert service.get_wifi_status()["connected"] is False
    with pytest.raises(AutomationError, match="speaker"):
        service.set_volume(50)
    with pytest.raises(AutomationError, match="LockWorkStation"):
        service.lock_computer()

    # Headless PySide6 screenshot capture works from worker thread via GUI bridge
    bridge = ScreenshotCaptureBridge()
    service.set_screenshot_saver(bridge.capture_to_file)
    shot = service.take_screenshot("bridge_test.png")
    assert Path(str(shot["path"])).is_file()


def test_coordinator_timeout_cancellation_audit_and_stage_boundaries(tmp_path: Path) -> None:
    cfg = AppConfig(data_dir=tmp_path)
    db = DatabaseManager(cfg.storage.db_path)
    db.initialize()
    audit_repo = AuditLogRepository(db)
    gate = PermissionGate(allow_system_actions=False)

    def _slow_cpu(_interval: float) -> float:
        time.sleep(0.35)
        return 10.0

    system_service = WindowsSystemService(
        screenshots_dir=cfg.automation.screenshots_dir,
        cpu_percent_fn=_slow_cpu,
    )
    coordinator = AutomationCoordinator(
        automation_config=cfg.automation,
        permission_gate=gate,
        audit_repository=audit_repo,
        system_service=system_service,
    )

    # 1. Timeout recorded in SQLite audit log
    timeout_req = ActionRequest(
        action_name="get_system_stats", target="cpu", params={"metric": "cpu"}
    )
    timeout_res = coordinator.execute_request(timeout_req, timeout_seconds=0.1)
    assert timeout_res.execution_status == ExecutionStatus.TIMEOUT
    audit_timeout = audit_repo.get_by_action_id(timeout_req.action_id)
    assert audit_timeout is not None
    assert audit_timeout.execution_status == ExecutionStatus.TIMEOUT.value

    # 2. Cancellation recorded cleanly
    cancel_evt = threading.Event()
    cancel_evt.set()
    cancel_req = ActionRequest(
        action_name="get_system_stats", target="ram", params={"metric": "ram"}
    )
    cancel_res = coordinator.execute_request(cancel_req, cancel_event=cancel_evt)
    assert cancel_res.execution_status == ExecutionStatus.CANCELLED
    audit_cancel = audit_repo.get_by_action_id(cancel_req.action_id)
    assert audit_cancel is not None
    assert audit_cancel.execution_status == ExecutionStatus.CANCELLED.value

    # 3. Unconfirmed Level 2 never executes directly through coordinator
    unconfirmed_req = ActionRequest(action_name="lock_computer")
    denied_res = coordinator.execute_request(unconfirmed_req, user_confirmed=False)
    assert denied_res.execution_status == ExecutionStatus.REJECTED
    assert denied_res.approval_status == ApprovalStatus.DENIED

    # 4. Future stage action blocked in Stage 3+
    stage4_req = ActionRequest(
        action_name="submit_web_form",
        target="https://example.com",
        params={"url": "https://example.com"},
    )
    stage4_res = coordinator.execute_request(stage4_req)
    assert stage4_res.execution_status == ExecutionStatus.REJECTED

    # 5. Level 3 dangerous action blocked
    shell_req = ActionRequest(
        action_name="run_shell", target="whoami", params={"command": "whoami"}
    )
    shell_res = coordinator.execute_request(shell_req, user_confirmed=True)
    assert shell_res.execution_status == ExecutionStatus.REJECTED
    assert shell_res.approval_status == ApprovalStatus.BLOCKED

    db.close()


def test_confirmation_dialog_and_full_quick_chat_voice_execution(
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    cfg = AppConfig(data_dir=tmp_path)
    db = DatabaseManager(cfg.storage.db_path)
    db.initialize()
    conv_repo = ConversationRepository(db)
    audit_repo = AuditLogRepository(db)

    provider = FakeAIProvider(chunks=("Normal ", "reply"))
    manager = ProviderManager(default_provider="fake")
    manager.register(provider, set_active=True)

    gate = PermissionGate(allow_system_actions=False)
    volume_history: list[int] = []
    system_service = WindowsSystemService(
        screenshots_dir=cfg.automation.screenshots_dir,
        cpu_percent_fn=lambda _i: 18.0,
        virtual_memory_fn=lambda: SimpleNamespace(
            total=8 * 1024**3,
            available=4 * 1024**3,
            percent=50.0,
        ),
        volume_setter_fn=lambda lvl: volume_history.append(lvl) or lvl,
    )
    automation_cfg = AutomationConfig(screenshots_dir=cfg.automation.screenshots_dir)
    automation_coordinator = AutomationCoordinator(
        automation_config=automation_cfg,
        permission_gate=gate,
        audit_repository=audit_repo,
        system_service=system_service,
    )
    intent_router = IntentRouter(
        provider_manager=manager,
        ai_config=cfg.ai,
        automation_config=automation_cfg,
        permission_gate=gate,
    )
    controller = ChatController(
        provider_manager=manager,
        repository=conv_repo,
        context_builder=ContextBuilder(),
        ai_config=cfg.ai,
        intent_router=intent_router,
        automation_coordinator=automation_coordinator,
    )

    # Verify AutomationConfirmationDialog exposes required fields & Approve/Cancel buttons
    vol_req = ActionRequest(action_name="set_volume", target="65", params={"level": 65})
    dlg = AutomationConfirmationDialog(vol_req, ActionTier.CONFIRM)
    qtbot.addWidget(dlg)
    assert "set_volume" in dlg.action_label.text()
    assert "65" in dlg.target_label.text()
    assert "Level 2" in dlg.tier_label.text()
    assert dlg.approve_button.text() == "Approve"
    assert dlg.cancel_button.text() == "Cancel"
    dlg.close()

    # Wire Full Chat + Quick Chat + Mascot + Fake VoiceManager
    machine = MascotStateMachine(happy_duration_ms=200)
    ui_coord = CompanionCoordinator(machine)
    voice_mgr = _RecordingVoiceManager(muted=False)

    main_win = MainWindow(
        controller,
        coordinator=ui_coord,
        voice_manager=voice_mgr,  # type: ignore[arg-type]
        auto_check_health=False,
    )
    quick_chat = QuickChatPopup(
        controller,
        ui_coord,
        voice_manager=voice_mgr,  # type: ignore[arg-type]
    )
    qtbot.addWidget(main_win)
    qtbot.addWidget(quick_chat)
    quick_chat.show_near_anchor(QRect(400, 400, 96, 96))

    # 1. Level 1 action via MainWindow voice transcript -> runs in worker, logs audit, speaks TTS
    main_win._on_voice_transcript_ready("Check RAM usage")
    qtbot.waitUntil(lambda: not main_win._is_streaming and not ui_coord.is_busy, timeout=3000)
    assert any("RAM usage is 50.0%" in s for s in voice_mgr.spoken_sentences)
    assert machine.state == CompanionState.HAPPY

    # 2. Level 2 action declined in QuickChat -> NEVER executes, logs DENIED in SQLite
    quick_chat._turn_helper.set_confirm_callback(lambda _req, _tier: False)
    vol_route = intent_router._validate_payload(
        {"intent": "set_volume", "arguments": {"level": 65}, "confidence": 0.99},
        source="text",
        source_path="llm",
        user_confirmed=False,
    )
    quick_chat.transcript.begin_assistant_stream()
    quick_chat._set_streaming_ui(True)
    ui_coord.begin_stream(ui_coord.active_conversation_id or 1)
    quick_chat._turn_helper._on_routed(ui_coord.active_conversation_id or 1, vol_route)
    qtbot.waitUntil(
        lambda: not quick_chat._is_streaming_local and not ui_coord.is_busy, timeout=3000
    )
    assert volume_history == []  # Never executed on Cancel!

    # 3. Level 2 action approved -> executes in worker, reports resulting volume, logs CONFIRMED
    vol_route_approved = intent_router._validate_payload(
        {"intent": "set_volume", "arguments": {"level": 65}, "confidence": 0.99},
        source="text",
        source_path="llm",
        user_confirmed=False,
    )
    quick_chat._turn_helper.set_confirm_callback(lambda _req, _tier: True)
    quick_chat.transcript.begin_assistant_stream()
    quick_chat._set_streaming_ui(True)
    ui_coord.begin_stream(ui_coord.active_conversation_id or 1)
    quick_chat._turn_helper._on_routed(ui_coord.active_conversation_id or 1, vol_route_approved)
    qtbot.waitUntil(
        lambda: not quick_chat._is_streaming_local and not ui_coord.is_busy, timeout=3000
    )
    assert volume_history == [65]

    logs = audit_repo.list_recent(limit=10)
    assert len(logs) >= 3
    statuses = {
        (entry.action_name, entry.approval_status, entry.execution_status) for entry in logs
    }
    assert ("get_system_stats", "auto_allowed", "success") in statuses
    assert ("set_volume", "denied", "rejected") in statuses
    assert ("set_volume", "confirmed", "success") in statuses

    quick_chat.close()
    main_win.close()
    db.close()
