"""Stage 6.4 tests for deterministic & LLM desktop input across Chat, Quick Chat, and Voice."""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

from PySide6.QtCore import QRect
from PySide6.QtWidgets import QDialog
from pytestqt.qtbot import QtBot

from nexa.ai.base import AIHealthStatus, AIRequestOptions, AIStreamChunk, ChatMessage
from nexa.ai.context_builder import ContextBuilder
from nexa.ai.manager import ProviderManager
from nexa.automation.coordinator import AutomationCoordinator
from nexa.automation.input_control import ForegroundWindowInfo, WindowsInputController
from nexa.automation.intent_router import IntentKind, IntentRouter
from nexa.automation.models import ActionTier, ApprovalStatus, ExecutionStatus
from nexa.core.chat_controller import ChatController
from nexa.core.config import AIConfig, AppConfig
from nexa.security.permissions import PermissionGate
from nexa.storage.db import DatabaseManager
from nexa.storage.repositories import AuditLogRepository, ConversationRepository
from nexa.ui.companion.coordinator import CompanionCoordinator
from nexa.ui.companion.quick_chat_popup import QuickChatPopup
from nexa.ui.companion.state_machine import MascotStateMachine
from nexa.ui.main_window import MainWindow
from nexa.voice.base import AudioDeviceInfo, RecordedAudio


class _FakePhase6AI:
    def __init__(self, scripted_json: list[str] | None = None) -> None:
        self._scripted = list(scripted_json or [])

    @property
    def provider_name(self) -> str:
        return "fake"

    def health_check(self, model: str) -> AIHealthStatus:
        return AIHealthStatus(available=True, provider_name="fake", model=model, model_ready=True)

    def list_models(self) -> list[str]:
        return ["qwen2.5:1.5b"]

    def chat(
        self,
        messages: list[ChatMessage],
        options: AIRequestOptions,
        cancel_event: threading.Event | None = None,
    ) -> str:
        if self._scripted:
            return self._scripted.pop(0)
        return '{"intent": "chat", "arguments": {}, "confidence": 0.99}'

    def chat_stream(
        self,
        messages: list[ChatMessage],
        options: AIRequestOptions,
        cancel_event: threading.Event | None = None,
    ):
        yield AIStreamChunk(content="Normal ", done=False)
        yield AIStreamChunk(content="reply.", done=True)


class _FakeVoiceMgr:
    def __init__(self, *, muted: bool = False) -> None:
        self.is_muted = muted
        self.is_recording = False
        self.is_speaking = False
        self.spoken: list[str] = []

    def list_input_devices(self) -> list[AudioDeviceInfo]:
        return []

    def list_tts_voices(self) -> list[str]:
        return ["en_US-lessac-medium"]

    def set_muted(self, muted: bool) -> None:
        self.is_muted = muted

    def start_recording(self, **_kwargs: object) -> None:
        self.is_recording = True

    def stop_recording(self) -> RecordedAudio:
        self.is_recording = False
        return RecordedAudio(b"\x01\x00" * 1600, 16000, 1, 0.5, 0.05, 0.05)

    def cancel_recording(self) -> None:
        self.is_recording = False

    def transcribe_audio(self, _audio: RecordedAudio, _cancel: object = None) -> str:
        return ""

    def begin_speech_session(self, on_error=None, on_finished=None) -> None:
        self._on_finished = on_finished

    def enqueue_speech_sentence(self, sentence: str) -> None:
        if not self.is_muted:
            self.spoken.append(sentence)

    def finish_speech_session(self) -> None:
        if getattr(self, "_on_finished", None):
            self._on_finished()

    def stop_speaking(self) -> None:
        self.is_speaking = False

    def unload_idle_models(self, *, force: bool = False) -> bool:
        return True

    def shutdown(self) -> None:
        return None


def _build_stage6_harness(
    tmp_path: Path,
    *,
    scripted_json: list[str] | None = None,
) -> SimpleNamespace:
    cfg = AppConfig(data_dir=tmp_path, ai=AIConfig(provider_name="fake"))
    db = DatabaseManager(cfg.storage.db_path)
    db.initialize()
    conv_repo = ConversationRepository(db)
    audit_repo = AuditLogRepository(db)
    gate = PermissionGate(allow_system_actions=False)

    fg_state = [
        ForegroundWindowInfo(
            hwnd=501,
            pid=9001,
            process_name="notepad.exe",
            title="Untitled - Notepad",
            is_elevated=False,
            is_password_focused=False,
            window_rect=(100, 100, 900, 700),
        )
    ]
    events: dict[str, list[object]] = {"typed": [], "keys": [], "hotkeys": [], "clicks": []}
    input_ctrl = WindowsInputController(
        cfg.automation.allowed_apps,
        allowed_input_apps=cfg.automation.allowed_input_apps,
        max_input_chars=cfg.automation.max_input_chars,
        foreground_inspector=lambda: fg_state[0],
        text_sender=lambda txt: events["typed"].append(txt) or len(txt),
        key_sender=lambda k: events["keys"].append(k) or 2,
        hotkey_sender=lambda hk: events["hotkeys"].append(hk) or 4,
        mouse_sender=lambda x, y, btn: events["clicks"].append((x, y, btn)) or 3,
        screen_bounds_getter=lambda: (0, 0, 1920, 1080),
    )

    mgr = ProviderManager(default_provider="fake")
    mgr.register(_FakePhase6AI(scripted_json), set_active=True)

    router = IntentRouter(mgr, cfg.ai, cfg.automation, gate)
    auto_coord = AutomationCoordinator(
        cfg.automation,
        gate,
        audit_repo,
        input_controller=input_ctrl,
    )
    controller = ChatController(
        mgr,
        conv_repo,
        ContextBuilder(),
        cfg.ai,
        intent_router=router,
        automation_coordinator=auto_coord,
    )
    ui_coord = CompanionCoordinator(MascotStateMachine(happy_duration_ms=80))
    voice_mgr = _FakeVoiceMgr(muted=False)
    return SimpleNamespace(
        db=db,
        audit_repo=audit_repo,
        fg_state=fg_state,
        events=events,
        controller=controller,
        auto_coord=auto_coord,
        ui_coord=ui_coord,
        voice_mgr=voice_mgr,
    )


def test_fast_path_and_llm_desktop_input_recognition_clarify_and_rejections(
    tmp_path: Path,
) -> None:
    scripted = [
        # Natural-language paraphrase classified via Ollama
        (
            '{"intent": "type_text", '
            '"arguments": {"text": "Quarterly notes ready", "app_name": "notepad"}, '
            '"confidence": 0.94}'
        ),
        (
            '{"intent": "send_hotkey", '
            '"arguments": {"keys": "ctrl+a", "app_name": "notepad"}, '
            '"confidence": 0.92}'
        ),
        # Creative request falls back to normal chat
        '{"intent": "chat", "arguments": {}, "confidence": 0.98}',
    ]
    h = _build_stage6_harness(tmp_path, scripted_json=scripted)
    try:
        # 1. Valid fast-path commands require Level 2 confirmation
        r_type = h.controller.route_user_input("Type Hello World into Notepad.", use_llm=False)
        assert r_type.kind == IntentKind.ACTION and r_type.requires_confirmation is True
        assert r_type.request is not None
        assert r_type.request.action_name == "type_text"
        assert r_type.request.params == {"text": "Hello World", "app_name": "notepad"}

        r_write = h.controller.route_user_input("Write Meeting at 5 PM in Notepad.", use_llm=False)
        assert r_write.kind == IntentKind.ACTION and r_write.request is not None
        assert r_write.request.params == {"text": "Meeting at 5 PM", "app_name": "notepad"}

        r_key = h.controller.route_user_input("Press tab twice in notepad.", use_llm=False)
        assert r_key.kind == IntentKind.ACTION and r_key.request is not None
        assert r_key.request.action_name == "press_key"
        assert r_key.request.params == {"key": "tab", "repeat": 2, "app_name": "notepad"}

        r_hk = h.controller.route_user_input("Press Ctrl+S in notepad.", use_llm=False)
        assert r_hk.kind == IntentKind.ACTION and r_hk.request is not None
        assert r_hk.request.action_name == "send_hotkey"
        assert r_hk.request.params == {"keys": "ctrl+s", "app_name": "notepad"}

        r_click = h.controller.route_user_input(
            "Double-click at 300, 350 inside notepad.", use_llm=False
        )
        assert r_click.kind == IntentKind.ACTION and r_click.request is not None
        assert r_click.request.action_name == "click_mouse"
        assert r_click.request.params == {
            "x": 300,
            "y": 350,
            "button": "double",
            "app_name": "notepad",
        }

        # 2. Ambiguous desktop commands ask for clarification
        for vague in (
            "Type something",
            "Press a key",
            "Send a shortcut",
            "Click the mouse",
            "Click at 250, 250",
        ):
            clar = h.controller.route_user_input(vague, use_llm=False)
            assert clar.kind == IntentKind.CLARIFY, vague
            assert clar.clarification_question

        # 3. Dangerous commands rejected cleanly
        for bad_cmd in (
            "Press Alt+F4",
            "Press Win",
            "Type hello into Chrome",
            "Type hello && calc in Notepad",
            "Type my password is SecretPassword99 in Notepad",
            "Click at -5, 100 in Notepad",
        ):
            rej = h.controller.route_user_input(bad_cmd, use_llm=False)
            assert rej.kind == IntentKind.REJECTED, bad_cmd

        # 4. Ollama LLM intent classification also requires Level 2 confirmation
        llm_type = h.controller.route_user_input("Put quarterly notes ready in my notepad")
        assert llm_type.kind == IntentKind.ACTION and llm_type.source_path == "llm"
        assert llm_type.requires_confirmation is True
        assert llm_type.tier == ActionTier.CONFIRM

        llm_hk = h.controller.route_user_input("Highlight everything in the editor")
        assert llm_hk.kind == IntentKind.ACTION and llm_hk.request is not None
        assert llm_hk.request.params["keys"] == "ctrl+a"

        # Normal writing prompt stays CHAT rather than typing into Notepad
        chat_res = h.controller.route_user_input("Write a short poem about spring")
        assert chat_res.kind == IntentKind.CHAT
    finally:
        h.db.close()


def test_full_chat_quick_chat_and_voice_desktop_input_pipeline(
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: object,
) -> None:
    import nexa.ui.automation_turn as aturn

    h = _build_stage6_harness(tmp_path)
    main_win = MainWindow(
        h.controller,
        coordinator=h.ui_coord,
        voice_manager=h.voice_mgr,  # type: ignore[arg-type]
        auto_check_health=False,
    )
    quick_chat = QuickChatPopup(
        h.controller,
        h.ui_coord,
        voice_manager=h.voice_mgr,  # type: ignore[arg-type]
    )
    qtbot.addWidget(main_win)
    qtbot.addWidget(quick_chat)
    quick_chat.show_near_anchor(QRect(200, 200, 90, 90))

    clarifications: list[str] = []
    h.ui_coord.clarification_requested.connect(clarifications.append)

    dialog_decisions = [
        QDialog.DialogCode.Rejected,  # 1. Full Chat decline
        QDialog.DialogCode.Accepted,  # 2. Full Chat approve type_text
        QDialog.DialogCode.Accepted,  # 3. Quick Chat approve send_hotkey
        QDialog.DialogCode.Accepted,  # 4. Voice approve click_mouse
        QDialog.DialogCode.Accepted,  # 5. Quick Chat wrong foreground app
    ]
    seen_dialogs: list[tuple[str, str]] = []

    def _fake_dialog_exec(dlg: object) -> QDialog.DialogCode:
        req = dlg._request  # type: ignore[attr-defined]
        seen_dialogs.append((req.action_name, dlg.target_label.text()))  # type: ignore[attr-defined]
        return dialog_decisions.pop(0)

    monkeypatch.setattr(aturn.AutomationConfirmationDialog, "exec", _fake_dialog_exec)  # type: ignore[attr-defined]

    try:
        # 1. Declined Level 2 confirmation in Full Chat -> 0 chars typed, DENIED audit logged
        main_win.input_edit.setPlainText("Type Secret draft in Notepad")
        main_win.send_button.click()
        qtbot.waitUntil(lambda: not main_win._is_streaming and not h.ui_coord.is_busy, timeout=3000)
        assert h.events["typed"] == []

        # 2. Approved Level 2 confirmation in Full Chat -> types once, audit hides typed content
        main_win.input_edit.setPlainText("Type Hello from Full Chat in Notepad")
        main_win.send_button.click()
        qtbot.waitUntil(lambda: not main_win._is_streaming and not h.ui_coord.is_busy, timeout=3000)
        assert h.events["typed"] == ["Hello from Full Chat"]

        # 3. Quick Chat executes approved shortcut and speaks feedback via VoiceManager
        quick_chat.input_edit.setPlainText("Press Ctrl+S in Notepad")
        quick_chat.send_button.click()
        qtbot.waitUntil(
            lambda: not quick_chat._is_streaming_local and not h.ui_coord.is_busy, timeout=3000
        )
        assert h.events["hotkeys"] == ["ctrl+s"]
        assert any("ctrl+s" in line.lower() for line in h.voice_mgr.spoken)

        # 4. Voice transcript runs through the exact same pipeline + Level 2 confirmation
        main_win._on_voice_transcript_ready("Click at 250, 260 in Notepad")
        qtbot.waitUntil(lambda: not main_win._is_streaming and not h.ui_coord.is_busy, timeout=3000)
        assert h.events["clicks"] == [(250, 260, "left")]

        # 5. Wrong foreground window (Chrome) blocks execution safely even after dialog approval
        h.fg_state[0] = ForegroundWindowInfo(
            hwnd=777,
            pid=8888,
            process_name="chrome.exe",
            title="Google Chrome",
            is_elevated=False,
            is_password_focused=False,
            window_rect=(0, 0, 1200, 800),
        )
        quick_chat.input_edit.setPlainText("Press enter")
        quick_chat.send_button.click()
        qtbot.waitUntil(
            lambda: not quick_chat._is_streaming_local and not h.ui_coord.is_busy, timeout=3000
        )
        assert h.events["keys"] == []
        assert not quick_chat.error_banner.isHidden()

        # 6. Ambiguous desktop command triggers clarification signal cleanly
        main_win.input_edit.setPlainText("Type something")
        main_win.send_button.click()
        qtbot.waitUntil(lambda: not main_win._is_streaming and not h.ui_coord.is_busy, timeout=3000)
        assert len(clarifications) == 1

        # Verify confirmation dialogs and audit privacy (raw typed prose never stored)
        assert [item[0] for item in seen_dialogs] == [
            "type_text",
            "type_text",
            "send_hotkey",
            "click_mouse",
            "press_key",
        ]
        audits = h.audit_repo.list_recent(limit=10)
        assert len(audits) == 5
        assert audits[-1].approval_status == ApprovalStatus.DENIED.value
        assert audits[0].execution_status == ExecutionStatus.FAILED.value
        assert all("Hello from Full Chat" not in row.target for row in audits)
        assert all("Secret draft" not in row.target for row in audits)
    finally:
        quick_chat.shutdown()
        quick_chat.close()
        main_win.prepare_for_quit()
        main_win.close()
        h.db.close()


def test_full_chat_and_quick_chat_normal_greeting_and_compound_open_type_regression(
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: object,
) -> None:
    import nexa.ui.automation_turn as aturn
    from nexa.automation.app_control import WindowHandleInfo, WindowsAppController
    from nexa.automation.browser_service import SafeBrowserService

    h = _build_stage6_harness(tmp_path)
    # Start focused on NEXA itself to prove single-prompt open_app_first focuses Notepad safely.
    h.fg_state[0] = ForegroundWindowInfo(
        hwnd=111,
        pid=2222,
        process_name="python.exe",
        title="NEXA",
        is_elevated=False,
        is_password_focused=False,
        window_rect=(0, 0, 1000, 700),
    )
    opened_apps: list[str] = []
    notepad_open = [False]
    opened_urls: list[str] = []

    fake_apps = WindowsAppController(
        h.controller.automation_coordinator._config.allowed_apps,  # type: ignore[union-attr]
        executable_resolver=lambda entry: tmp_path / entry.executable,
        process_spawner=lambda exe, _args: (
            opened_apps.append(exe.name) or notepad_open.__setitem__(0, True) or 4242
        ),
        window_enumerator=lambda: (
            [WindowHandleInfo(hwnd=501, pid=4242, process_name="notepad.exe", title="Notepad")]
            if notepad_open[0]
            else []
        ),
        process_enumerator=lambda: {4242: "notepad.exe"} if notepad_open[0] else {},
        window_focuser=lambda _hwnd: (
            h.fg_state.__setitem__(
                0,
                ForegroundWindowInfo(
                    hwnd=501,
                    pid=4242,
                    process_name="notepad.exe",
                    title="Notepad",
                    is_elevated=False,
                    is_password_focused=False,
                    window_rect=(100, 100, 900, 700),
                ),
            )
            or True
        ),
    )
    fake_browser = SafeBrowserService(
        h.controller.automation_coordinator._config.approved_roots,  # type: ignore[union-attr]
        browser_opener=lambda url: opened_urls.append(url) or True,
    )
    h.auto_coord._apps = fake_apps
    h.auto_coord._browser = fake_browser

    decisions = [QDialog.DialogCode.Rejected, QDialog.DialogCode.Accepted]
    monkeypatch.setattr(  # type: ignore[attr-defined]
        aturn.AutomationConfirmationDialog,
        "exec",
        lambda _dlg: decisions.pop(0),
    )

    main_win = MainWindow(
        h.controller,
        coordinator=h.ui_coord,
        voice_manager=h.voice_mgr,  # type: ignore[arg-type]
        auto_check_health=False,
    )
    quick_chat = QuickChatPopup(
        h.controller,
        h.ui_coord,
        voice_manager=h.voice_mgr,  # type: ignore[arg-type]
    )
    qtbot.addWidget(main_win)
    qtbot.addWidget(quick_chat)
    main_win.show()
    quick_chat.show()

    try:
        # 1. Normal greeting "HI" in Full Chat streams normal AI chat reply cleanly
        main_win.input_edit.setPlainText("HI")
        main_win.send_button.click()
        qtbot.waitUntil(lambda: not main_win._is_streaming and not h.ui_coord.is_busy, timeout=3000)

        # 2. Normal greeting "How are you?" in Quick Chat streams normal AI chat reply cleanly
        quick_chat.input_edit.setPlainText("How are you?")
        quick_chat.send_button.click()
        qtbot.waitUntil(
            lambda: not quick_chat._is_streaming_local and not h.ui_coord.is_busy, timeout=3000
        )

        # 3. Declining single-prompt "open notepad and type hello" neither opens Notepad nor types
        main_win.input_edit.setPlainText("open notepad and type secret")
        main_win.send_button.click()
        qtbot.waitUntil(lambda: not main_win._is_streaming and not h.ui_coord.is_busy, timeout=3000)
        assert opened_apps == []
        assert h.events["typed"] == []

        # 4. Approving "open notepad and type hello" opens, focuses, and types in ONE prompt
        main_win.input_edit.setPlainText("open notepad and type hello")
        main_win.send_button.click()
        qtbot.waitUntil(lambda: not main_win._is_streaming and not h.ui_coord.is_busy, timeout=3000)
        assert opened_apps == ["notepad.exe"]
        assert h.events["typed"] == ["hello"]

        # 5. Single-prompt Chrome search bar command executes Google search URL cleanly
        main_win.input_edit.setPlainText(
            "open chrome and type in the search bar youtube and enter it"
        )
        main_win.send_button.click()
        qtbot.waitUntil(lambda: not main_win._is_streaming and not h.ui_coord.is_busy, timeout=3000)
        assert opened_urls == ["https://www.google.com/search?q=youtube"]

        conv = h.controller.list_conversations(limit=1)[0]
        messages = [msg.content for msg in h.controller.get_messages(conv.id)]
        assert any("Normal reply." in msg for msg in messages)
        assert any("Typed 5 characters into Notepad." in msg for msg in messages)
        assert all("Unknown automation action 'registered'" not in msg for msg in messages)
    finally:
        quick_chat.shutdown()
        quick_chat.close()
        main_win.prepare_for_quit()
        main_win.close()
        h.db.close()
