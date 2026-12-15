"""Stage 6 end-to-end integration, security, voice, UI sync, and reliability tests."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import SimpleNamespace

import httpx
from PySide6.QtCore import QRect
from pytestqt.qtbot import QtBot

from nexa.ai.base import AIHealthStatus, AIProvider, AIRequestOptions, AIStreamChunk, ChatMessage
from nexa.ai.context_builder import ContextBuilder
from nexa.ai.manager import ProviderManager
from nexa.automation.app_control import WindowHandleInfo, WindowsAppController
from nexa.automation.browser_service import SafeBrowserService
from nexa.automation.coordinator import AutomationCoordinator
from nexa.automation.intent_router import IntentKind, IntentRouter
from nexa.automation.models import (
    ActionRequest,
    ExecutionStatus,
)
from nexa.automation.system_service import WindowsSystemService
from nexa.core.chat_controller import ChatController
from nexa.core.config import AppConfig, AutomationConfig, default_allowed_apps
from nexa.core.exceptions import ProviderUnavailableError
from nexa.security.permissions import PermissionGate
from nexa.storage.db import DatabaseManager
from nexa.storage.repositories import AuditLogRepository, ConversationRepository
from nexa.ui.companion.coordinator import CompanionCoordinator
from nexa.ui.companion.quick_chat_popup import QuickChatPopup
from nexa.ui.companion.state_machine import CompanionState, MascotStateMachine
from nexa.ui.main_window import MainWindow


class _E2EAIProvider(AIProvider):
    """Scriptable offline AI provider supporting delays, errors, and streamed chat."""

    def __init__(
        self,
        responses: list[str] | None = None,
        *,
        delay_seconds: float = 0.0,
        raise_error: Exception | None = None,
    ) -> None:
        self._responses = list(responses or [])
        self._delay = delay_seconds
        self._raise_error = raise_error
        self.chat_calls = 0

    @property
    def provider_name(self) -> str:
        return "e2e-ollama"

    def health_check(self, model: str) -> AIHealthStatus:
        avail = self._raise_error is None
        return AIHealthStatus(
            available=avail,
            provider_name=self.provider_name,
            model=model,
            model_ready=avail,
            message="Ready" if avail else "Ollama offline",
        )

    def list_models(self) -> list[str]:
        return ["qwen2.5:1.5b"]

    def chat_stream(
        self,
        messages: Sequence[ChatMessage],
        options: AIRequestOptions,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[AIStreamChunk]:
        reply = self.chat(messages, options, cancel_event=cancel_event)
        yield AIStreamChunk(content=reply, done=False, model=options.model)
        yield AIStreamChunk(content="", done=True, model=options.model)

    def chat(
        self,
        messages: Sequence[ChatMessage],
        options: AIRequestOptions,
        cancel_event: threading.Event | None = None,
    ) -> str:
        self.chat_calls += 1
        if self._delay > 0:
            deadline = time.monotonic() + self._delay
            while time.monotonic() < deadline:
                if cancel_event is not None and cancel_event.is_set():
                    return ""
                time.sleep(0.02)
        if self._raise_error is not None:
            raise self._raise_error
        if self._responses:
            return self._responses.pop(0)
        return '{"intent":"chat","arguments":{},"confidence":0.95}'


class _E2EVoiceManager:
    """Offline VoiceManager double tracking TTS output, mute state, and immediate Stop."""

    def __init__(self, *, muted: bool = False) -> None:
        self.is_muted = muted
        self.is_recording = False
        self.is_speaking = False
        self.spoken_sentences: list[str] = []
        self.stop_calls = 0
        self._on_finished = None

    def set_muted(self, muted: bool) -> None:
        self.is_muted = muted

    def begin_speech_session(self, *, on_error=None, on_finished=None) -> None:
        self.is_speaking = True
        self._on_finished = on_finished

    def enqueue_speech_sentence(self, text: str) -> None:
        self.spoken_sentences.append(text)

    def finish_speech_session(self) -> None:
        # Leave is_speaking True briefly if testing manual stop; otherwise finish cleanly
        if self._on_finished is not None and self.is_speaking:
            self.is_speaking = False
            self._on_finished()

    def stop_speaking(self) -> None:
        self.stop_calls += 1
        self.is_speaking = False

    def cancel_recording(self) -> None:
        self.is_recording = False

    def shutdown(self) -> None:
        self.stop_speaking()


def _build_e2e_harness(
    tmp_path: Path,
    *,
    provider: _E2EAIProvider | None = None,
    muted: bool = False,
    http_handler=None,
    slow_cpu: float = 0.0,
):
    downloads = (tmp_path / "Downloads").resolve()
    desktop = (tmp_path / "Desktop").resolve()
    downloads.mkdir(parents=True, exist_ok=True)
    desktop.mkdir(parents=True, exist_ok=True)

    cfg = AppConfig(data_dir=tmp_path / "data")
    db = DatabaseManager(cfg.storage.db_path)
    db.initialize()
    conv_repo = ConversationRepository(db)
    audit_repo = AuditLogRepository(db)

    ai_provider = provider or _E2EAIProvider()
    manager = ProviderManager(default_provider="e2e-ollama")
    manager.register(ai_provider, set_active=True)

    launched_apps: list[str] = []
    opened_urls: list[str] = []
    fake_exe = tmp_path / "app.exe"
    fake_exe.write_text("", encoding="utf-8")

    apps = WindowsAppController(
        default_allowed_apps(),
        executable_resolver=lambda _entry: fake_exe,
        process_spawner=lambda path, _args: launched_apps.append(path.name) or 1111,
        window_enumerator=lambda: [WindowHandleInfo(1, 1111, "notepad.exe", "Notepad")],
        process_enumerator=lambda: {1111: "notepad.exe"},
    )

    def _cpu(_i: float) -> float:
        if slow_cpu > 0:
            time.sleep(slow_cpu)
        return 19.5

    system = WindowsSystemService(
        screenshots_dir=cfg.automation.screenshots_dir,
        cpu_percent_fn=_cpu,
        virtual_memory_fn=lambda: SimpleNamespace(
            total=8 * 1024**3,
            available=3.2 * 1024**3,
            percent=60.0,
        ),
        disk_usage_fn=lambda _r: SimpleNamespace(
            total=256 * 1024**3,
            used=156 * 1024**3,
            free=100 * 1024**3,
            percent=60.9,
        ),
        battery_fn=lambda: SimpleNamespace(percent=78.0, power_plugged=True, secsleft=-1),
        wlan_query_fn=lambda: (0, "State : connected\nSSID : TestWiFi\nSignal : 90%\n", ""),
        volume_setter_fn=lambda lvl: lvl,
        workstation_locker_fn=lambda: True,
    )

    def _default_http(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/doc":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                text="<html><title>Python Tutorial</title><p>Welcome to Python.</p></html>",
            )
        if request.url.path == "/notes.txt":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/plain"},
                content=b"Stage 6 text payload",
            )
        return httpx.Response(404, text="Not found")

    auto_cfg = AutomationConfig(
        screenshots_dir=cfg.automation.screenshots_dir,
        approved_roots=(downloads, desktop),
        action_timeout_seconds=1.5,
    )
    browser = SafeBrowserService(
        approved_roots=auto_cfg.approved_roots,
        provider_manager=manager,
        ai_config=cfg.ai,
        browser_opener=lambda url: opened_urls.append(url) or True,
        transport=httpx.MockTransport(http_handler or _default_http),
    )
    gate = PermissionGate(allow_system_actions=False)
    auto_coord = AutomationCoordinator(
        automation_config=auto_cfg,
        permission_gate=gate,
        audit_repository=audit_repo,
        app_controller=apps,
        system_service=system,
        browser_service=browser,
    )
    router = IntentRouter(
        provider_manager=manager,
        ai_config=cfg.ai,
        automation_config=auto_cfg,
        permission_gate=gate,
    )
    controller = ChatController(
        provider_manager=manager,
        repository=conv_repo,
        context_builder=ContextBuilder(),
        ai_config=cfg.ai,
        intent_router=router,
        automation_coordinator=auto_coord,
    )
    voice_mgr = _E2EVoiceManager(muted=muted)
    machine = MascotStateMachine(happy_duration_ms=150)
    ui_coord = CompanionCoordinator(machine)

    return SimpleNamespace(
        db=db,
        downloads=downloads,
        desktop=desktop,
        audit_repo=audit_repo,
        ai_provider=ai_provider,
        launched_apps=launched_apps,
        opened_urls=opened_urls,
        router=router,
        auto_coord=auto_coord,
        controller=controller,
        voice_mgr=voice_mgr,
        machine=machine,
        ui_coord=ui_coord,
    )


def test_stage6_natural_language_commands_and_clarifications(tmp_path: Path) -> None:
    h = _build_e2e_harness(tmp_path)

    # Complete fast-path commands from Stage 6 Section 2
    direct_cases = [
        ("Open Notepad.", "open_app"),
        ("Open Chrome.", "open_app"),
        ("Check CPU and RAM usage.", "get_system_stats"),
        ("Check battery status.", "get_battery_status"),
        ("Check disk space.", "get_disk_space"),
        ("Search for file notes.txt", "search_files"),
        (f"List files in {h.downloads}", "list_directory"),
        ("Search the web for Python tutorials.", "web_search"),
        ("Read webpage https://example.com/doc", "read_webpage"),
        ("Summarize webpage https://example.com/doc", "summarize_webpage"),
        ("Download https://example.com/notes.txt", "download_file"),
    ]
    for phrase, expected_intent in direct_cases:
        route = h.controller.route_user_input(phrase, use_llm=False)
        assert route.kind == IntentKind.ACTION, f"Failed for {phrase}"
        assert route.request and route.request.action_name == expected_intent

    # Incomplete or ambiguous commands ask for clarification rather than guessing
    incomplete_phrases = (
        "Search for a file.",
        "Read a text document.",
        "Create a folder.",
        "Rename a file.",
        "Open a website.",
        "Read a webpage.",
        "Summarize a webpage.",
        "Download a text file.",
    )
    for phrase in incomplete_phrases:
        route = h.controller.route_user_input(phrase, use_llm=False)
        assert route.kind == IntentKind.CLARIFY, (
            f"Expected CLARIFY for '{phrase}', got {route.kind}"
        )
        assert route.clarification_question

    # Verified natural-language LLM variations (rename_file, create_folder, read_document)
    sample_doc = h.downloads / "todo.txt"
    sample_doc.write_text("Buy milk", encoding="utf-8")
    folder_path = h.desktop / "StudyNotes"
    for payload, expected_action in (
        (
            {
                "intent": "create_folder",
                "arguments": {"path": str(folder_path)},
                "confidence": 0.94,
            },
            "create_folder",
        ),
        (
            {
                "intent": "rename_file",
                "arguments": {"path": str(sample_doc), "new_name": "todo_done.txt"},
                "confidence": 0.95,
            },
            "rename_file",
        ),
        (
            {"intent": "read_document", "arguments": {"path": str(sample_doc)}, "confidence": 0.96},
            "read_document",
        ),
    ):
        h.ai_provider._responses.append(json.dumps(payload))
        res = h.controller.route_user_input(f"Please run {expected_action}")
        assert res.kind == IntentKind.ACTION
        assert res.request and res.request.action_name == expected_action

    h.db.close()


def test_stage6_voice_tts_feedback_stop_mute_and_errors(
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    h = _build_e2e_harness(tmp_path, muted=False)
    main_win = MainWindow(
        h.controller,
        coordinator=h.ui_coord,
        voice_manager=h.voice_mgr,  # type: ignore[arg-type]
        auto_check_health=False,
    )
    qtbot.addWidget(main_win)

    # 1. Voice Level 1 success speaks feedback
    main_win._on_voice_transcript_ready("Check CPU and RAM usage.")
    qtbot.waitUntil(lambda: not main_win._is_streaming and not h.ui_coord.is_busy, timeout=3000)
    assert any("CPU usage is 19.5%" in s for s in h.voice_mgr.spoken_sentences)
    assert h.machine.state == CompanionState.HAPPY

    # 2. Voice Level 2 denied speaks denial notice and never executes
    h.voice_mgr.spoken_sentences.clear()
    main_win._turn_helper.set_confirm_callback(lambda _req, _tier: False)
    main_win._on_voice_transcript_ready("Download https://example.com/notes.txt")
    qtbot.waitUntil(lambda: not main_win._is_streaming and not h.ui_coord.is_busy, timeout=3000)
    assert any("not approved" in s.lower() for s in h.voice_mgr.spoken_sentences)
    assert not (h.downloads / "notes.txt").exists()

    # 3. Voice Level 2 approved executes and speaks success
    h.voice_mgr.spoken_sentences.clear()
    main_win._turn_helper.set_confirm_callback(lambda _req, _tier: True)
    main_win._on_voice_transcript_ready("Download https://example.com/notes.txt")
    qtbot.waitUntil(lambda: not main_win._is_streaming and not h.ui_coord.is_busy, timeout=3000)
    assert (h.downloads / "notes.txt").is_file()
    assert any("notes.txt" in s for s in h.voice_mgr.spoken_sentences)

    # 4. Error response speaks error feedback & sets mascot ERROR
    h.voice_mgr.spoken_sentences.clear()
    main_win._on_voice_transcript_ready(f"Read document {h.downloads / 'missing.txt'}")
    qtbot.waitUntil(lambda: not main_win._is_streaming and not h.ui_coord.is_busy, timeout=3000)
    assert any("does not exist" in s.lower() for s in h.voice_mgr.spoken_sentences)
    assert h.machine.state == CompanionState.ERROR

    # 5. Stop Voice interrupts playback cleanly
    h.voice_mgr.is_speaking = True
    main_win._voice_bridge.stop_speaking()
    assert h.voice_mgr.stop_calls >= 1
    assert h.voice_mgr.is_speaking is False

    # 6. Muted mode suppresses all TTS playback across actions & errors
    h.voice_mgr.spoken_sentences.clear()
    main_win._voice_bridge.toggle_mute()
    assert h.voice_mgr.is_muted is True
    main_win._on_voice_transcript_ready("Check battery status.")
    qtbot.waitUntil(lambda: not main_win._is_streaming and not h.ui_coord.is_busy, timeout=3000)
    main_win._on_voice_transcript_ready(f"Read document {h.downloads / 'missing2.txt'}")
    qtbot.waitUntil(lambda: not main_win._is_streaming and not h.ui_coord.is_busy, timeout=3000)
    assert h.voice_mgr.spoken_sentences == []

    main_win.close()
    h.db.close()


def test_stage6_full_quick_chat_sync_no_duplicates_and_rapid_clicks(
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    h = _build_e2e_harness(tmp_path, muted=True)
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
    quick_chat.show_near_anchor(QRect(350, 350, 96, 96))

    # Rapid double clicks in Quick Chat must execute ONLY once (single busy lock)
    quick_chat.input_edit.setPlainText("Open Notepad.")
    quick_chat.send_button.click()
    quick_chat.send_button.click()
    qtbot.waitUntil(
        lambda: not quick_chat._is_streaming_local and not h.ui_coord.is_busy,
        timeout=3000,
    )
    assert len(h.launched_apps) == 1
    assert quick_chat.transcript.bubble_count == 2
    assert main_win.transcript.bubble_count == 2

    # Command sent in Full Chat syncs to Quick Chat cleanly with zero duplicate messages
    main_win.input_edit.setPlainText("Check disk space.")
    main_win.send_button.click()
    qtbot.waitUntil(lambda: not main_win._is_streaming and not h.ui_coord.is_busy, timeout=3000)
    assert main_win.transcript.bubble_count == 4
    assert quick_chat.transcript.bubble_count == 4

    conv_id = h.ui_coord.active_conversation_id
    assert conv_id is not None
    msgs = h.controller.get_messages(conv_id)
    assert len(msgs) == 4
    assert len(h.audit_repo.list_recent(limit=10)) == 2

    quick_chat.close()
    main_win.close()
    h.db.close()


def test_stage6_reliability_outages_cancellation_timeout_and_security(
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    # 1. Network unavailable & Ollama unavailable during summarize_webpage
    def _offline_net(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Network unreachable", request=request)

    offline_provider = _E2EAIProvider(
        raise_error=ProviderUnavailableError("Cannot connect to Ollama at http://127.0.0.1:11434.")
    )
    h = _build_e2e_harness(
        tmp_path,
        provider=offline_provider,
        muted=True,
        http_handler=_offline_net,
        slow_cpu=0.0,
    )
    main_win = MainWindow(
        h.controller,
        coordinator=h.ui_coord,
        voice_manager=h.voice_mgr,  # type: ignore[arg-type]
        auto_check_health=False,
    )
    qtbot.addWidget(main_win)

    # Internet unavailable on read_webpage -> clean error banner, responsive recovery
    main_win.input_edit.setPlainText("Read webpage https://example.com/doc")
    main_win.send_button.click()
    qtbot.waitUntil(lambda: not main_win._is_streaming and not h.ui_coord.is_busy, timeout=3000)
    assert not main_win.error_banner.isHidden()
    assert h.machine.state == CompanionState.ERROR

    # Ollama unavailable during LLM routing -> clean error banner, no stuck busy lock
    main_win.hide_error()
    main_win.input_edit.setPlainText("Please organize my thoughts on neural networks")
    main_win.send_button.click()
    qtbot.waitUntil(lambda: not main_win._is_streaming and not h.ui_coord.is_busy, timeout=3000)
    assert not main_win.error_banner.isHidden()
    assert "ollama" in main_win.error_label.text().lower()
    assert main_win._cancel_event is None

    # Local fast-path still works even while Ollama is offline!
    main_win.hide_error()
    main_win.input_edit.setPlainText("Check battery status.")
    main_win.send_button.click()
    qtbot.waitUntil(lambda: not main_win._is_streaming and not h.ui_coord.is_busy, timeout=3000)
    assert main_win.error_banner.isHidden()
    assert h.machine.state == CompanionState.HAPPY

    # 2. User cancels mid-IntentRouteWorker when LLM is slow -> cleanly unlocks UI & coordinator
    h.ai_provider._raise_error = None
    h.ai_provider._delay = 1.5
    main_win.input_edit.setPlainText("Explain quantum entanglement briefly")
    main_win.send_button.click()
    qtbot.waitUntil(lambda: main_win._is_streaming, timeout=1000)
    main_win.cancel_active_stream()
    qtbot.waitUntil(lambda: not main_win._is_streaming and not h.ui_coord.is_busy, timeout=3000)
    assert main_win.send_button.text() == "Send"
    assert h.machine.state == CompanionState.IDLE

    # 3. Worker timeout in AutomationCoordinator records TIMEOUT cleanly
    h.ai_provider._delay = 0.0
    timeout_h = _build_e2e_harness(tmp_path / "timeout_run", muted=True, slow_cpu=2.0)
    timeout_res = timeout_h.auto_coord.execute_request(
        ActionRequest(action_name="get_system_stats", target="cpu", params={"metric": "cpu"}),
        timeout_seconds=0.1,
    )
    assert timeout_res.execution_status == ExecutionStatus.TIMEOUT
    assert (
        timeout_h.audit_repo.get_by_action_id(timeout_res.action_id).execution_status == "timeout"
    )  # type: ignore[union-attr]

    # 4. Security boundaries remain intact (SSRF, outside path, Level 3)
    for bad_req in (
        ActionRequest(
            action_name="read_webpage",
            target="https://169.254.169.254/",
            params={"url": "https://169.254.169.254/"},
        ),
        ActionRequest(
            action_name="read_document",
            target=r"C:\Windows\System32\drivers\etc\hosts",
            params={"path": r"C:\Windows\System32\drivers\etc\hosts"},
        ),
        ActionRequest(action_name="run_powershell", target="whoami", params={"command": "whoami"}),
        ActionRequest(action_name="delete_file", target="x", params={"path": "x"}),
    ):
        res = h.auto_coord.execute_request(bad_req, user_confirmed=True)
        assert res.execution_status in {ExecutionStatus.FAILED, ExecutionStatus.REJECTED}

    # Summarize fails cleanly with NexaError message (never "Unexpected automation error")
    offline_sum_provider = _E2EAIProvider(
        delay_seconds=0.0,
        raise_error=ProviderUnavailableError("Ollama offline"),
    )
    ok_web_h = _build_e2e_harness(tmp_path / "sum_offline", provider=offline_sum_provider)
    sum_res = ok_web_h.auto_coord.execute_request(
        ActionRequest(
            action_name="summarize_webpage",
            target="https://example.com/doc",
            params={"url": "https://example.com/doc"},
        )
    )
    assert sum_res.execution_status == ExecutionStatus.FAILED
    assert "Unexpected automation error" not in sum_res.message
    assert "Ollama offline" in sum_res.message

    # Repeated sequential commands stay responsive and audit log captures outcomes
    for _idx in range(3):
        rep_res = h.auto_coord.execute_request(
            ActionRequest(action_name="get_disk_space", target="", params={})
        )
        assert rep_res.execution_status == ExecutionStatus.SUCCESS
        assert rep_res.data["free_gb"] == 100.0
    assert len(h.audit_repo.list_recent(limit=30)) >= 5

    # Ensure shutdown cleanly stops any leftover threads
    main_win.prepare_for_quit()
    main_win.close()
    timeout_h.db.close()
    ok_web_h.db.close()
    h.db.close()
