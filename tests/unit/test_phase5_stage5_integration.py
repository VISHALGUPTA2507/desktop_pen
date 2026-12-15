"""Phase 5.5 end-to-end integration tests for Memory, Tasks, Reminders NL commands & UI."""

from __future__ import annotations

import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

from PySide6.QtCore import QRect, QThread
from PySide6.QtWidgets import QDialog
from pytestqt.qtbot import QtBot

from nexa.ai.base import AIHealthStatus, AIRequestOptions, ChatMessage
from nexa.ai.context_builder import ContextBuilder
from nexa.ai.manager import ProviderManager
from nexa.automation.coordinator import STAGE5_PHASE5_ACTIONS, AutomationCoordinator
from nexa.automation.intent_router import IntentKind, IntentRouter
from nexa.automation.models import ActionRequest, ActionTier, ApprovalStatus, ExecutionStatus
from nexa.automation.phase5_dispatch import Phase5ActionDispatcher
from nexa.automation.policy import ACTION_TIERS
from nexa.automation.registry import default_tool_registry
from nexa.core.chat_controller import ChatController
from nexa.core.config import AIConfig, AppConfig
from nexa.core.exceptions import PermissionDeniedError, ProviderUnavailableError, StorageError
from nexa.memory.service import MemoryService
from nexa.reminders.scheduler import ReminderScheduler
from nexa.reminders.service import ReminderService
from nexa.security.permissions import PermissionGate
from nexa.storage.db import DatabaseManager
from nexa.storage.repositories import (
    AuditLogRepository,
    ConversationRepository,
    MemoryRepository,
    ReminderRepository,
    TaskRepository,
)
from nexa.tasks.service import TaskService
from nexa.ui.companion.coordinator import CompanionCoordinator
from nexa.ui.companion.quick_chat_popup import QuickChatPopup
from nexa.ui.companion.state_machine import MascotStateMachine
from nexa.ui.main_window import MainWindow
from nexa.voice.base import AudioDeviceInfo, RecordedAudio


class _FakePhase5Provider:
    def __init__(self, *, offline: bool = False) -> None:
        self.offline = offline
        self.calls: list[list[ChatMessage]] = []

    @property
    def provider_name(self) -> str:
        return "fake"

    def health_check(self, model: str) -> AIHealthStatus:
        return AIHealthStatus(
            available=not self.offline, model_ready=not self.offline, message="OK"
        )

    def chat(
        self,
        messages: list[ChatMessage],
        options: AIRequestOptions,
        cancel_event: threading.Event | None = None,
    ) -> str:
        if self.offline:
            raise ProviderUnavailableError("Ollama offline at http://127.0.0.1:11434.")
        self.calls.append(messages)
        return '{"intent": "chat", "arguments": {}, "confidence": 0.99}'

    def chat_stream(
        self,
        messages: list[ChatMessage],
        options: AIRequestOptions,
        cancel_event: threading.Event | None = None,
    ):
        if self.offline:
            raise ProviderUnavailableError("Ollama offline at http://127.0.0.1:11434.")
        self.calls.append(messages)
        from nexa.ai.base import AIStreamChunk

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


def _build_full_harness(tmp_path: Path, *, offline: bool = False) -> SimpleNamespace:
    cfg = AppConfig(data_dir=tmp_path, ai=AIConfig(provider_name="fake"))
    db = DatabaseManager(cfg.storage.db_path)
    db.initialize()
    conv_repo = ConversationRepository(db)
    audit_repo = AuditLogRepository(db)
    mem_repo = MemoryRepository(db)
    task_repo = TaskRepository(db)
    rem_repo = ReminderRepository(db)

    gate = PermissionGate(allow_system_actions=False)
    mem_svc = MemoryService(mem_repo, permission_gate=gate)
    task_svc = TaskService(task_repo, permission_gate=gate)
    rem_svc = ReminderService(rem_repo, task_repository=task_repo, permission_gate=gate)

    provider = _FakePhase5Provider(offline=offline)
    mgr = ProviderManager(default_provider="fake")
    mgr.register(provider, set_active=True)

    router = IntentRouter(
        provider_manager=mgr,
        ai_config=cfg.ai,
        automation_config=cfg.automation,
        permission_gate=gate,
    )
    auto_coord = AutomationCoordinator(
        automation_config=cfg.automation,
        permission_gate=gate,
        audit_repository=audit_repo,
        provider_manager=mgr,
        ai_config=cfg.ai,
        memory_service=mem_svc,
        task_service=task_svc,
        reminder_service=rem_svc,
    )
    controller = ChatController(
        provider_manager=mgr,
        repository=conv_repo,
        context_builder=ContextBuilder(),
        ai_config=cfg.ai,
        intent_router=router,
        automation_coordinator=auto_coord,
        memory_service=mem_svc,
    )
    ui_coord = CompanionCoordinator(MascotStateMachine(happy_duration_ms=100))
    voice_mgr = _FakeVoiceMgr(muted=False)
    return SimpleNamespace(
        db=db,
        provider=provider,
        mem_svc=mem_svc,
        task_svc=task_svc,
        rem_svc=rem_svc,
        controller=controller,
        auto_coord=auto_coord,
        ui_coord=ui_coord,
        voice_mgr=voice_mgr,
    )


def test_nl_memory_task_reminder_commands_and_security_boundaries(tmp_path: Path) -> None:
    h = _build_full_harness(tmp_path)
    try:
        # 1. Explicit memory remember, query, update, and confirmed forget
        rem_route = h.controller.route_user_input("Remember that I prefer Python.", use_llm=False)
        assert rem_route.kind == IntentKind.ACTION and rem_route.request is not None
        assert rem_route.request.action_name == "remember_memory"
        res = h.controller.execute_automation_action(rem_route.request)
        assert res.execution_status.value == "success"
        assert len(h.mem_svc.list_memories()) == 1

        pref_route = h.controller.route_user_input(
            "What do you remember about my preferences?", use_llm=False
        )
        assert pref_route.request is not None
        pref_res = h.controller.execute_automation_action(pref_route.request)
        assert "Python" in pref_res.message

        upd_route = h.controller.route_user_input(
            "Update my preferred programming language to Python 3.14.", use_llm=False
        )
        assert upd_route.request is not None and upd_route.request.action_name == "update_memory"
        upd_res = h.controller.execute_automation_action(upd_route.request)
        assert "Python 3.14" in upd_res.message

        forget_route = h.controller.route_user_input(
            "Forget my previous preference.", use_llm=False
        )
        assert forget_route.kind == IntentKind.ACTION
        assert forget_route.requires_confirmation is True
        assert forget_route.request is not None
        # Without user_confirmed=True, PermissionGate blocks deletion
        denied = h.controller.execute_automation_action(forget_route.request, user_confirmed=False)
        assert denied.execution_status.value == "rejected"
        assert len(h.mem_svc.list_memories()) == 1
        # With confirmation, deletion succeeds
        ok = h.controller.execute_automation_action(forget_route.request, user_confirmed=True)
        assert ok.execution_status.value == "success"
        assert h.mem_svc.list_memories() == []

        # Casual conversation NEVER creates memories; secrets NEVER bypass validator
        casual = h.controller.route_user_input("I like drinking tea on rainy days.", use_llm=False)
        assert casual.kind == IntentKind.CHAT
        secret = h.controller.route_user_input(
            "Remember my password is SecretPassword99!", use_llm=False
        )
        assert secret.kind == IntentKind.REJECTED
        assert h.mem_svc.list_memories() == []

        # 2. Task commands: create, list, overdue, complete, duplicate clarify, confirmed cancel
        c_route = h.controller.route_user_input(
            "Create a high-priority task to finish my resume.", use_llm=False
        )
        assert c_route.request is not None and c_route.request.action_name == "create_task"
        c_res = h.controller.execute_automation_action(c_route.request)
        assert "high-priority" in c_res.message

        # Duplicate task name asks user instead of overwriting
        dup_res = h.controller.execute_automation_action(c_route.request)
        assert "already have an active task" in dup_res.message.lower()

        pending_route = h.controller.route_user_input("Show my pending tasks.", use_llm=False)
        assert pending_route.request is not None
        p_res = h.controller.execute_automation_action(pending_route.request)
        assert "finish my resume" in p_res.message

        comp_route = h.controller.route_user_input(
            "Mark my resume task as completed.", use_llm=False
        )
        assert comp_route.request is not None
        comp_res = h.controller.execute_automation_action(comp_route.request)
        assert "completed" in comp_res.message.lower()

        # Overdue listing + cancel confirmation
        h.task_svc.create_task(
            "Old audit task",
            due_at=datetime.now(UTC) - timedelta(hours=3),
            allow_past_due=True,
        )
        over_route = h.controller.route_user_input("What tasks are overdue?", use_llm=False)
        assert over_route.request is not None
        over_res = h.controller.execute_automation_action(over_route.request)
        assert "Old audit task" in over_res.message

        cancel_route = h.controller.route_user_input("Cancel my old audit task.", use_llm=False)
        assert cancel_route.requires_confirmation is True and cancel_route.request is not None
        assert (
            h.controller.execute_automation_action(
                cancel_route.request, user_confirmed=False
            ).execution_status.value
            == "rejected"
        )
        assert (
            h.controller.execute_automation_action(
                cancel_route.request, user_confirmed=True
            ).execution_status.value
            == "success"
        )

        # 3. Reminder commands & ambiguous dates
        ambig = h.controller.route_user_input(
            "Remind me to check emails sometime soon.", use_llm=False
        )
        assert ambig.kind == IntentKind.CLARIFY

        ml_route = h.controller.route_user_input(
            "Remind me to complete my ML project tomorrow at 6 PM.", use_llm=False
        )
        assert ml_route.request is not None and ml_route.request.action_name == "create_reminder"
        ml_res = h.controller.execute_automation_action(ml_route.request)
        assert "complete my ml project" in ml_res.message.lower()

        active_r = h.controller.route_user_input("Show my active reminders.", use_llm=False)
        assert active_r.request is not None
        assert "complete my ml project" in (
            h.controller.execute_automation_action(active_r.request).message.lower()
        )

        snooze_r = h.controller.route_user_input(
            "Snooze this reminder for 10 minutes.", use_llm=False
        )
        assert snooze_r.request is not None
        snooze_res = h.controller.execute_automation_action(snooze_r.request)
        assert "10 minutes" in snooze_res.message

        cancel_r = h.controller.route_user_input("Cancel this reminder.", use_llm=False)
        assert cancel_r.requires_confirmation is True and cancel_r.request is not None
        assert (
            h.controller.execute_automation_action(
                cancel_r.request, user_confirmed=True
            ).execution_status.value
            == "success"
        )
    finally:
        h.db.close()


def test_main_window_panels_voice_quick_chat_and_ollama_offline(
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    h = _build_full_harness(tmp_path, offline=True)
    main_win = MainWindow(
        h.controller,
        coordinator=h.ui_coord,
        voice_manager=h.voice_mgr,  # type: ignore[arg-type]
        memory_service=h.mem_svc,
        task_service=h.task_svc,
        reminder_service=h.rem_svc,
        auto_check_health=False,
    )
    quick_chat = QuickChatPopup(
        h.controller,
        h.ui_coord,
        voice_manager=h.voice_mgr,  # type: ignore[arg-type]
    )
    scheduler = ReminderScheduler(
        h.rem_svc,
        coordinator=h.ui_coord,
        voice_manager=h.voice_mgr,  # type: ignore[arg-type]
    )
    qtbot.addWidget(main_win)
    qtbot.addWidget(quick_chat)
    quick_chat.show_near_anchor(QRect(300, 300, 96, 96))

    try:
        assert main_win.memory_panel is not None
        assert main_win.tasks_panel is not None
        assert main_win.reminders_panel is not None

        # 1. Deterministic voice command works cleanly EVEN WHEN Ollama is offline
        main_win._on_voice_transcript_ready("Remember that I prefer PySide6.")
        qtbot.waitUntil(lambda: not main_win._is_streaming and not h.ui_coord.is_busy, timeout=3000)
        assert len(h.mem_svc.list_memories()) == 1
        assert any("Remembered" in line for line in h.voice_mgr.spoken)

        # 2. Quick Chat text command creates task and automatically syncs TasksPanel
        quick_chat.input_edit.setPlainText("Create an urgent task to deploy phase 5.")
        quick_chat.send_button.click()
        qtbot.waitUntil(
            lambda: not quick_chat._is_streaming_local and not h.ui_coord.is_busy, timeout=3000
        )
        assert main_win.tasks_panel.task_list.count() == 1

        # 3. Switch tabs cleanly between Chat, Memory, Tasks, Reminders
        main_win._nav_buttons["memory"].click()
        assert main_win.workspace_stack.currentWidget() is main_win.memory_panel
        assert main_win.memory_panel.memory_list.count() == 1

        # Confirmation-declined forget leaves memory intact; approved removes it
        main_win.memory_panel.memory_list.setCurrentRow(0)
        main_win.memory_panel.set_confirm_callback(lambda _t, _m: False)
        main_win.memory_panel.forget_button.click()
        assert main_win.memory_panel.memory_list.count() == 1

        main_win.memory_panel.set_confirm_callback(lambda _t, _m: True)
        main_win.memory_panel.forget_button.click()
        assert main_win.memory_panel.memory_list.count() == 0

        # Tasks tab UI operations: complete & confirmed cancel
        main_win._nav_buttons["tasks"].click()
        assert main_win.workspace_stack.currentWidget() is main_win.tasks_panel
        main_win.tasks_panel.task_list.setCurrentRow(0)
        main_win.tasks_panel.complete_button.click()
        assert h.task_svc.list_tasks(status="completed") != []

        # Reminders tab UI create + notification banner + snooze
        main_win._nav_buttons["reminders"].click()
        assert main_win.workspace_stack.currentWidget() is main_win.reminders_panel
        main_win.reminders_panel.title_input.setText("Phase 5 Review")
        main_win.reminders_panel.remind_at_input.setText("tomorrow at 10 AM")
        main_win.reminders_panel.create_button.click()
        assert main_win.reminders_panel.reminder_list.count() == 1

        # Trigger an overdue reminder and verify banner + panel refresh
        h.rem_svc.create_reminder(
            "Triggered UI alert",
            datetime.now(UTC) - timedelta(seconds=5),
            allow_past=True,
        )
        scheduler.check_due_reminders()
        qtbot.waitUntil(lambda: not main_win.reminder_banner.isHidden(), timeout=2000)
        assert "Triggered UI alert" in main_win.reminder_label.text()

        # 4. Return to Chat tab and confirm Ollama offline shows graceful error banner
        main_win._nav_buttons["chat"].click()
        main_win.input_edit.setPlainText("Explain quantum mechanics gently.")
        main_win.send_button.click()
        qtbot.waitUntil(lambda: not main_win._is_streaming and not h.ui_coord.is_busy, timeout=3000)
        assert not main_win.error_banner.isHidden()
        assert "ollama" in main_win.error_label.text().lower()
    finally:
        scheduler.shutdown()
        quick_chat.shutdown()
        quick_chat.close()
        main_win.prepare_for_quit()
        main_win.close()
        h.db.close()


class _FixedIntentProvider(_FakePhase5Provider):
    def __init__(self, json_reply: str) -> None:
        super().__init__(offline=False)
        self._json_reply = json_reply

    def chat(
        self,
        messages: list[ChatMessage],
        options: AIRequestOptions,
        cancel_event: threading.Event | None = None,
    ) -> str:
        self.calls.append(messages)
        return self._json_reply


def test_llm_memory_consent_boundary_and_dispatcher_guards(
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    h = _build_full_harness(tmp_path)
    sneaky_json = (
        '{"intent": "remember_memory", '
        '"arguments": {"content": "User likes tea", "category": "preference"}, '
        '"confidence": 0.99}'
    )
    h.provider.chat = _FixedIntentProvider(sneaky_json).chat  # type: ignore[method-assign]
    h.audit_repo = AuditLogRepository(h.db)
    main_win = MainWindow(
        h.controller,
        coordinator=h.ui_coord,
        voice_manager=h.voice_mgr,  # type: ignore[arg-type]
        memory_service=h.mem_svc,
        task_service=h.task_svc,
        reminder_service=h.rem_svc,
        auto_check_health=False,
    )
    quick_chat = QuickChatPopup(
        h.controller,
        h.ui_coord,
        voice_manager=h.voice_mgr,  # type: ignore[arg-type]
    )
    qtbot.addWidget(main_win)
    qtbot.addWidget(quick_chat)
    try:
        # 1. Casual statements & questions must stay CHAT even when LLM returns remember_memory
        for casual_msg in (
            "I like drinking tea every evening.",
            "Do I prefer black tea or coffee?",
            "Actually I switched to Neovim yesterday.",
        ):
            routed = h.controller.route_user_input(casual_msg, use_llm=True)
            assert routed.kind == IntentKind.CHAT

        # 2. Full Chat, Quick Chat, and Voice casual messages fall back to chat with 0 memory writes
        main_win.input_edit.setPlainText("My favorite drink is masala chai.")
        main_win.send_button.click()
        qtbot.waitUntil(lambda: not main_win._is_streaming and not h.ui_coord.is_busy, timeout=3000)

        quick_chat.show_near_anchor(QRect(200, 200, 80, 80))
        quick_chat.input_edit.setPlainText("Is my favorite IDE VS Code?")
        quick_chat.send_button.click()
        qtbot.waitUntil(
            lambda: not quick_chat._is_streaming_local and not h.ui_coord.is_busy, timeout=3000
        )

        main_win._on_voice_transcript_ready("I usually work late at night.")
        qtbot.waitUntil(lambda: not main_win._is_streaming and not h.ui_coord.is_busy, timeout=3000)
        assert h.mem_svc.list_memories() == []

        # 3. Direct coordinator & dispatcher calls without consent are strictly blocked
        direct_rem = h.auto_coord.execute_request(
            ActionRequest(
                action_name="remember_memory",
                params={"content": "Bypassed memory"},
            ),
            user_confirmed=False,
        )
        assert direct_rem.execution_status == ExecutionStatus.REJECTED
        assert direct_rem.approval_status == ApprovalStatus.DENIED
        assert h.mem_svc.list_memories() == []

        direct_upd = h.auto_coord.execute_request(
            ActionRequest(
                action_name="update_memory",
                params={"identifier": "tea", "content": "coffee"},
            ),
            user_confirmed=False,
        )
        assert direct_upd.execution_status == ExecutionStatus.REJECTED

        dispatcher = Phase5ActionDispatcher(memory_service=h.mem_svc)
        import pytest

        with pytest.raises(PermissionDeniedError):
            dispatcher.dispatch("remember_memory", {"content": "Direct secret"})
        with pytest.raises(PermissionDeniedError):
            dispatcher.dispatch("forget_memory", {"identifier": "tea"})

        # 4. Explicit directive classified via LLM asks Level 2 confirmation before saving
        polite = h.controller.route_user_input(
            "Keep in mind that I drink espresso.",
            use_llm=True,
        )
        assert polite.kind == IntentKind.ACTION
        assert polite.source_path == "llm"
        assert polite.requires_confirmation is True
        assert polite.tier == ActionTier.CONFIRM
        assert polite.request is not None

        # Declining confirmation keeps DB empty; approving a fresh request persists it
        denied = h.controller.execute_automation_action(polite.request, user_confirmed=False)
        assert denied.execution_status == ExecutionStatus.REJECTED
        assert h.mem_svc.list_memories() == []

        polite_approve = h.controller.route_user_input(
            "Keep in mind that I drink espresso.",
            use_llm=True,
        )
        assert polite_approve.request is not None
        approved = h.controller.execute_automation_action(
            polite_approve.request, user_confirmed=True
        )
        assert approved.execution_status == ExecutionStatus.SUCCESS
        assert len(h.mem_svc.list_memories()) == 1

        # 5. Broad 'prefer' update fallback must NOT touch unrelated preferences
        h.mem_svc.forget_memory(h.mem_svc.list_memories()[0].id, user_confirmed=True)
        h.mem_svc.remember_memory(
            "I prefer dark mode", category="preference", explicit_user_consent=True
        )
        unrelated_upd = h.controller.route_user_input(
            "Update my preferred editor to VS Code.", use_llm=False
        )
        assert unrelated_upd.request is not None
        upd_out = h.controller.execute_automation_action(unrelated_upd.request)
        assert upd_out.execution_status == ExecutionStatus.CLARIFY
        saved_mems = h.mem_svc.list_memories()
        assert len(saved_mems) == 1
        assert saved_mems[0].content == "I prefer dark mode"
    finally:
        quick_chat.shutdown()
        quick_chat.close()
        main_win.prepare_for_quit()
        main_win.close()
        h.db.close()


def test_tool_registry_phase5_consistency_and_all_registered_operations(tmp_path: Path) -> None:
    h = _build_full_harness(tmp_path)
    try:
        registry = default_tool_registry()
        expected_tiers = {
            "remember_memory": ActionTier.SAFE,
            "update_memory": ActionTier.SAFE,
            "search_memories": ActionTier.SAFE,
            "list_memories": ActionTier.SAFE,
            "forget_memory": ActionTier.CONFIRM,
            "create_task": ActionTier.SAFE,
            "get_task": ActionTier.SAFE,
            "list_tasks": ActionTier.SAFE,
            "search_tasks": ActionTier.SAFE,
            "update_task": ActionTier.SAFE,
            "complete_task": ActionTier.SAFE,
            "cancel_task": ActionTier.CONFIRM,
            "delete_task": ActionTier.CONFIRM,
            "create_reminder": ActionTier.SAFE,
            "get_reminder": ActionTier.SAFE,
            "list_reminders": ActionTier.SAFE,
            "snooze_reminder": ActionTier.SAFE,
            "complete_reminder": ActionTier.SAFE,
            "dismiss_reminder": ActionTier.CONFIRM,
            "cancel_reminder": ActionTier.CONFIRM,
            "delete_reminder": ActionTier.CONFIRM,
        }
        assert set(expected_tiers) == set(STAGE5_PHASE5_ACTIONS)
        for name, tier in expected_tiers.items():
            assert ACTION_TIERS[name] == tier
            spec = registry.get(name)
            assert spec is not None, f"Missing ToolSpec for {name}"
            assert spec.tier == tier
            assert spec.requires_confirmation is (tier == ActionTier.CONFIRM)

        # Exercise search_tasks, get_task, update_task, delete_task
        t1 = h.task_svc.create_task("Write quarterly report", priority="high").task
        assert t1 is not None
        search_r = h.controller.route_user_input("Search my tasks for quarterly", use_llm=False)
        assert search_r.request is not None and search_r.request.action_name == "search_tasks"
        assert (
            "Write quarterly report"
            in h.controller.execute_automation_action(search_r.request).message
        )

        get_r = h.controller.route_user_input(f"Show task #{t1.id}", use_llm=False)
        assert get_r.request is not None and get_r.request.action_name == "get_task"
        assert (
            "Write quarterly report"
            in h.controller.execute_automation_action(get_r.request).message
        )

        del_r = h.controller.route_user_input(f"Delete task #{t1.id}", use_llm=False)
        assert del_r.requires_confirmation is True and del_r.request is not None
        assert del_r.request.action_name == "delete_task"
        assert (
            h.controller.execute_automation_action(
                del_r.request, user_confirmed=False
            ).execution_status
            == ExecutionStatus.REJECTED
        )
        del_r2 = h.controller.route_user_input(f"Delete task #{t1.id}", use_llm=False)
        assert del_r2.request is not None
        assert (
            h.controller.execute_automation_action(
                del_r2.request, user_confirmed=True
            ).execution_status
            == ExecutionStatus.SUCCESS
        )
        assert h.task_svc.get_task(t1.id) is None

        # Exercise get_reminder, dismiss_reminder (distinct from cancel_reminder), delete_reminder
        r1 = h.rem_svc.create_reminder("Standup call", "tomorrow at 9 AM").reminder
        assert r1 is not None
        get_rem = h.controller.route_user_input(f"Get reminder #{r1.id}", use_llm=False)
        assert get_rem.request is not None and get_rem.request.action_name == "get_reminder"
        assert "Standup call" in h.controller.execute_automation_action(get_rem.request).message

        dismiss_r = h.controller.route_user_input(f"Dismiss reminder #{r1.id}", use_llm=False)
        assert dismiss_r.requires_confirmation is True and dismiss_r.request is not None
        assert dismiss_r.request.action_name == "dismiss_reminder"
        assert (
            h.controller.execute_automation_action(
                dismiss_r.request, user_confirmed=False
            ).execution_status
            == ExecutionStatus.REJECTED
        )
        dismiss_r2 = h.controller.route_user_input(f"Dismiss reminder #{r1.id}", use_llm=False)
        assert dismiss_r2.request is not None
        assert (
            h.controller.execute_automation_action(
                dismiss_r2.request, user_confirmed=True
            ).execution_status
            == ExecutionStatus.SUCCESS
        )
        assert h.rem_svc.get_reminder(r1.id).status == "dismissed"  # type: ignore[union-attr]

        del_rem = h.controller.route_user_input(f"Delete reminder #{r1.id}", use_llm=False)
        assert del_rem.requires_confirmation is True and del_rem.request is not None
        assert del_rem.request.action_name == "delete_reminder"
        assert (
            h.controller.execute_automation_action(
                del_rem.request, user_confirmed=True
            ).execution_status
            == ExecutionStatus.SUCCESS
        )
        assert h.rem_svc.get_reminder(r1.id) is None
    finally:
        h.db.close()


def test_bare_time_reminders_ambiguities_and_clarify_audit_statuses(
    tmp_path: Path,
    monkeypatch: object,
) -> None:
    import nexa.automation.phase5_dispatch as p5d

    h = _build_full_harness(tmp_path)
    audit_repo = AuditLogRepository(h.db)
    try:
        # 1. Bare time "at 5 PM" when 5 PM is in the future (ref 10:00 AM local)
        morning_local = datetime(2026, 12, 20, 10, 0, tzinfo=p5d.resolve_timezone(None))
        orig_parse = p5d.parse_natural_datetime
        monkeypatch.setattr(  # type: ignore[attr-defined]
            p5d,
            "parse_natural_datetime",
            lambda text, **kw: orig_parse(text, reference_now=morning_local),
        )
        r_ok = h.controller.route_user_input("Remind me to stretch at 5 PM.", use_llm=False)
        assert r_ok.request is not None
        res_ok = h.controller.execute_automation_action(r_ok.request)
        assert res_ok.execution_status == ExecutionStatus.SUCCESS
        assert len(h.rem_svc.list_reminders()) == 1

        # 2. Bare time "at 5 PM" when 5 PM already passed today (ref 8:00 PM local) -> CLARIFY
        evening_local = datetime(2026, 12, 20, 20, 0, tzinfo=p5d.resolve_timezone(None))
        monkeypatch.setattr(  # type: ignore[attr-defined]
            p5d,
            "parse_natural_datetime",
            lambda text, **kw: orig_parse(text, reference_now=evening_local),
        )
        r_past = h.controller.route_user_input("Remind me to call home at 5 PM.", use_llm=False)
        assert r_past.request is not None
        res_past = h.controller.execute_automation_action(r_past.request)
        assert res_past.execution_status == ExecutionStatus.CLARIFY
        assert "tomorrow at 5 PM" in res_past.message
        assert len(h.rem_svc.list_reminders()) == 1

        # 3. Ambiguous task, reminder, and preference memory matches -> CLARIFY + audit status
        h.task_svc.create_task("Tax report Q1", allow_duplicate=True)
        h.task_svc.create_task("Tax report Q2", allow_duplicate=True)
        amb_task = h.controller.route_user_input("Complete my report task.", use_llm=False)
        assert amb_task.request is not None
        amb_task_res = h.controller.execute_automation_action(amb_task.request)
        assert amb_task_res.execution_status == ExecutionStatus.CLARIFY
        assert "Multiple tasks matched" in amb_task_res.message

        # Duplicate task creation -> ExecutionStatus.DUPLICATE in result and audit log
        dup_task = h.controller.route_user_input("Create task Tax report Q1.", use_llm=False)
        assert dup_task.request is not None
        dup_res = h.controller.execute_automation_action(dup_task.request)
        assert dup_res.execution_status == ExecutionStatus.DUPLICATE

        h.rem_svc.create_reminder("Sync alpha", "tomorrow at 10 AM")
        h.rem_svc.create_reminder("Sync beta", "tomorrow at 11 AM")
        amb_rem = h.controller.route_user_input(
            "Snooze reminder Sync for 15 minutes", use_llm=False
        )
        assert amb_rem.request is not None
        amb_rem_res = h.controller.execute_automation_action(amb_rem.request)
        assert amb_rem_res.execution_status == ExecutionStatus.CLARIFY

        h.mem_svc.remember_memory(
            "I prefer Python",
            category="preference",
            memory_key="pref_lang",
            explicit_user_consent=True,
        )
        h.mem_svc.remember_memory(
            "I prefer dark theme",
            category="preference",
            memory_key="pref_theme",
            explicit_user_consent=True,
        )
        amb_mem = h.controller.route_user_input("Forget my previous preference.", use_llm=False)
        assert amb_mem.request is not None
        amb_mem_res = h.controller.execute_automation_action(amb_mem.request, user_confirmed=True)
        assert amb_mem_res.execution_status == ExecutionStatus.CLARIFY
        assert len(h.mem_svc.list_memories()) == 2

        recent_statuses = {row.execution_status for row in audit_repo.list_recent(limit=20)}
        assert "clarify" in recent_statuses
        assert "duplicate" in recent_statuses
    finally:
        h.db.close()


def test_ui_panels_overdue_updates_filters_crud_errors_and_dialogs(
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: object,
) -> None:
    import nexa.ui.automation_turn as aturn

    h = _build_full_harness(tmp_path)
    main_win = MainWindow(
        h.controller,
        coordinator=h.ui_coord,
        voice_manager=h.voice_mgr,  # type: ignore[arg-type]
        memory_service=h.mem_svc,
        task_service=h.task_svc,
        reminder_service=h.rem_svc,
        auto_check_health=False,
    )
    quick_chat = QuickChatPopup(
        h.controller,
        h.ui_coord,
        voice_manager=h.voice_mgr,  # type: ignore[arg-type]
    )
    qtbot.addWidget(main_win)
    qtbot.addWidget(quick_chat)
    try:
        assert main_win.memory_panel is not None
        assert main_win.tasks_panel is not None
        assert main_win.reminders_panel is not None

        # 1. Overdue task update preserves past due_at without failing validation
        past_due = (datetime.now(UTC) - timedelta(hours=5)).replace(microsecond=0)
        overdue = h.task_svc.create_task(
            "Overdue tax filing",
            priority="medium",
            due_at=past_due,
            allow_past_due=True,
        ).task
        assert overdue is not None
        main_win.tasks_panel.refresh()
        main_win.tasks_panel.task_list.setCurrentRow(0)
        main_win.tasks_panel.title_input.setText("Overdue tax filing (Urgent)")
        idx_urgent = main_win.tasks_panel.priority_combo.findData("urgent")
        main_win.tasks_panel.priority_combo.setCurrentIndex(idx_urgent)
        main_win.tasks_panel.update_button.click()

        updated_task = h.task_svc.get_task(overdue.id)
        assert updated_task is not None
        assert updated_task.title == "Overdue tax filing (Urgent)"
        assert updated_task.priority == "urgent"
        assert updated_task.due_at == overdue.due_at

        # Task filters, duplicate confirm, cancel & delete confirmations
        idx_over = main_win.tasks_panel.status_filter.findData("overdue")
        main_win.tasks_panel.status_filter.setCurrentIndex(idx_over)
        assert main_win.tasks_panel.task_list.count() == 1
        main_win.tasks_panel.status_filter.setCurrentIndex(0)

        main_win.tasks_panel.task_list.setCurrentRow(0)
        main_win.tasks_panel.set_confirm_callback(lambda _t, _m: False)
        main_win.tasks_panel.cancel_button.click()
        assert h.task_svc.get_task(overdue.id).status == "pending"  # type: ignore[union-attr]
        main_win.tasks_panel.set_confirm_callback(lambda _t, _m: True)
        main_win.tasks_panel.cancel_button.click()
        assert h.task_svc.get_task(overdue.id).status == "cancelled"  # type: ignore[union-attr]

        main_win.tasks_panel.task_list.setCurrentRow(0)
        main_win.tasks_panel.set_confirm_callback(lambda _t, _m: False)
        main_win.tasks_panel.delete_button.click()
        assert h.task_svc.get_task(overdue.id) is not None
        main_win.tasks_panel.set_confirm_callback(lambda _t, _m: True)
        main_win.tasks_panel.delete_button.click()
        assert h.task_svc.get_task(overdue.id) is None
        assert "No tasks match" in main_win.tasks_panel.list_info_label.text()

        # 2. RemindersPanel snooze, dismiss & delete with filter checks
        rem = h.rem_svc.create_reminder("Water plants", "tomorrow at 8 AM").reminder
        assert rem is not None
        main_win.reminders_panel.refresh()
        main_win.reminders_panel.reminder_list.setCurrentRow(0)
        main_win.reminders_panel.snooze_button.click()
        assert h.rem_svc.get_reminder(rem.id).snooze_count == 1  # type: ignore[union-attr]

        main_win.reminders_panel.reminder_list.setCurrentRow(0)
        main_win.reminders_panel.set_confirm_callback(lambda _t, _m: True)
        main_win.reminders_panel.dismiss_button.click()
        assert h.rem_svc.get_reminder(rem.id).status == "dismissed"  # type: ignore[union-attr]

        idx_dis = main_win.reminders_panel.filter_combo.findData("dismissed")
        main_win.reminders_panel.filter_combo.setCurrentIndex(idx_dis)
        assert main_win.reminders_panel.reminder_list.count() == 1
        main_win.reminders_panel.reminder_list.setCurrentRow(0)
        main_win.reminders_panel.delete_button.click()
        assert h.rem_svc.get_reminder(rem.id) is None

        # 3. NexaError handling inside MemoryPanel / TasksPanel / RemindersPanel slots
        def _raise_storage(*_a: object, **_kw: object) -> object:
            raise StorageError("Simulated DB lock")

        h.mem_svc.remember_memory(
            "I use pytest", category="habit", memory_key="k_pytest", explicit_user_consent=True
        )
        main_win.memory_panel.refresh()
        main_win.memory_panel.memory_list.setCurrentRow(0)
        main_win.memory_panel.set_confirm_callback(lambda _t, _m: True)
        monkeypatch.setattr(h.mem_svc, "forget_memory", _raise_storage)  # type: ignore[attr-defined]
        main_win.memory_panel.forget_button.click()
        assert "Simulated DB lock" in main_win.memory_panel.status_label.text()

        # 4. Real AutomationConfirmationDialog integration in Full Chat and Quick Chat
        t_confirm = h.task_svc.create_task("Legacy cleanup task").task
        assert t_confirm is not None
        dialog_outcomes: list[QDialog.DialogCode] = [
            QDialog.DialogCode.Rejected,
            QDialog.DialogCode.Accepted,
        ]
        seen_dialogs: list[str] = []

        def _fake_dialog_exec(dlg: object) -> QDialog.DialogCode:
            seen_dialogs.append(dlg._request.action_name)  # type: ignore[attr-defined]
            return dialog_outcomes.pop(0)

        monkeypatch.setattr(  # type: ignore[attr-defined]
            aturn.AutomationConfirmationDialog,
            "exec",
            _fake_dialog_exec,
        )
        clarifications: list[str] = []
        h.ui_coord.clarification_requested.connect(clarifications.append)

        # Decline via MainWindow confirmation dialog -> task stays pending
        main_win.input_edit.setPlainText(f"Delete task #{t_confirm.id}")
        main_win.send_button.click()
        qtbot.waitUntil(lambda: not main_win._is_streaming and not h.ui_coord.is_busy, timeout=3000)
        assert h.task_svc.get_task(t_confirm.id) is not None

        # Approve via QuickChat confirmation dialog -> task deleted & TasksPanel synced
        quick_chat.show_near_anchor(QRect(240, 240, 80, 80))
        quick_chat.input_edit.setPlainText(f"Delete task #{t_confirm.id}")
        quick_chat.send_button.click()
        qtbot.waitUntil(
            lambda: not quick_chat._is_streaming_local and not h.ui_coord.is_busy, timeout=3000
        )
        assert seen_dialogs == ["delete_task", "delete_task"]
        assert h.task_svc.get_task(t_confirm.id) is None

        # 5. Clarification signal fires on ambiguous/duplicate worker completion & no dup execution
        h.task_svc.create_task("Unique deploy check")
        main_win._on_voice_transcript_ready("Create task Unique deploy check")
        qtbot.waitUntil(lambda: not main_win._is_streaming and not h.ui_coord.is_busy, timeout=3000)
        assert len(h.task_svc.search_tasks("Unique deploy check")) == 1
        main_win._on_voice_transcript_ready("Create task Unique deploy check")
        qtbot.waitUntil(lambda: not main_win._is_streaming and not h.ui_coord.is_busy, timeout=3000)
        assert any("already have an active task" in msg.lower() for msg in clarifications)

        # 6. Stale QThread cleanup guard does not wipe a newer active thread
        t_old = QThread()
        t_new = QThread()
        main_win._chat_thread = t_new
        main_win._clear_chat_thread(t_old)
        assert main_win._chat_thread is t_new
        quick_chat._chat_thread = t_new
        quick_chat._clear_chat_thread(t_old)
        assert quick_chat._chat_thread is t_new
    finally:
        quick_chat.shutdown()
        quick_chat.close()
        main_win.prepare_for_quit()
        main_win.close()
        h.db.close()


def test_question_based_memory_consent_spoofing_and_legitimate_commands(
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    h = _build_full_harness(tmp_path)
    sneaky_spoof_json = (
        '{"intent": "remember_memory", '
        '"arguments": {"content": "Spoofed entry", "explicit_user_consent": true}, '
        '"confidence": 0.99}'
    )
    h.provider.chat = _FixedIntentProvider(sneaky_spoof_json).chat  # type: ignore[method-assign]
    main_win = MainWindow(
        h.controller,
        coordinator=h.ui_coord,
        voice_manager=h.voice_mgr,  # type: ignore[arg-type]
        memory_service=h.mem_svc,
        task_service=h.task_svc,
        reminder_service=h.rem_svc,
        auto_check_health=False,
    )
    qtbot.addWidget(main_win)
    try:
        # 1. Pre-seed one memory to verify questions never update existing records either
        h.mem_svc.remember_memory(
            "existing seed memory",
            category="fact",
            memory_key="seed_fact",
            explicit_user_consent=True,
        )

        recall_questions = (
            "Can you remember my favorite color?",
            "Could you remember what I said earlier?",
            "Would you remember my preferences?",
            "Do you remember my favorite color?",
            "Can you remember this information?",
            "Remember my favorite color?",
            "Save preference dark mode?",
            "Update my preferred editor to Neovim?",
        )
        for question in recall_questions:
            # Deterministic fast-path must NEVER treat a question as remember/update_memory
            fp_route = h.controller.route_user_input(question, use_llm=False)
            assert fp_route.kind != IntentKind.ACTION, question
            # Even with LLM proposing remember_memory + spoofed explicit_user_consent=true -> CHAT
            llm_route = h.controller.route_user_input(question, use_llm=True)
            assert llm_route.kind == IntentKind.CHAT, question

        # "What do you remember about me?" stays read-only list_memories
        what_route = h.controller.route_user_input("What do you remember about me?", use_llm=False)
        assert what_route.kind == IntentKind.ACTION
        assert what_route.request is not None
        assert what_route.request.action_name == "list_memories"

        # JSON argument spoofing with explicit_user_consent=true must be rejected even on imperative
        spoofed_imp = h.controller.route_user_input(
            "Keep in mind that I like green tea.", use_llm=True
        )
        assert spoofed_imp.kind == IntentKind.REJECTED
        assert "explicit_user_consent" in (spoofed_imp.error or "")

        # Verify zero unintended writes or mutations in SQLite
        memories = h.mem_svc.list_memories()
        assert len(memories) == 1
        assert memories[0].content == "existing seed memory"

        # 2. End-to-end MainWindow submit of question falls back safely without creating memory
        main_win.input_edit.setPlainText("Can you remember my favorite color?")
        main_win.send_button.click()
        qtbot.waitUntil(lambda: not main_win._is_streaming and not h.ui_coord.is_busy, timeout=3000)
        assert len(h.mem_svc.list_memories()) == 1

        # 3. Preserve legitimate explicit memory commands end-to-end
        for cmd in (
            "Remember that I prefer Python.",
            "Please remember my preferred language is English.",
            "Save this preference: dark mode.",
        ):
            routed = h.controller.route_user_input(cmd, use_llm=False)
            assert routed.kind == IntentKind.ACTION
            assert routed.request is not None and routed.request.action_name == "remember_memory"
            assert routed.request.explicit_user_consent is True
            res = h.controller.execute_automation_action(routed.request)
            assert res.execution_status == ExecutionStatus.SUCCESS

        upd = h.controller.route_user_input(
            "Update my preferred language to English.", use_llm=False
        )
        assert upd.kind == IntentKind.ACTION
        assert upd.request is not None and upd.request.action_name == "update_memory"
        assert upd.request.explicit_user_consent is True
        upd_res = h.controller.execute_automation_action(upd.request)
        assert upd_res.execution_status == ExecutionStatus.SUCCESS
        assert "English" in upd_res.message
    finally:
        main_win.prepare_for_quit()
        main_win.close()
        h.db.close()


def test_ui_panel_error_handling_duplicate_confirm_due_clear_and_pagination(
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: object,
) -> None:
    h = _build_full_harness(tmp_path)
    main_win = MainWindow(
        h.controller,
        coordinator=h.ui_coord,
        voice_manager=h.voice_mgr,  # type: ignore[arg-type]
        memory_service=h.mem_svc,
        task_service=h.task_svc,
        reminder_service=h.rem_svc,
        auto_check_health=False,
    )
    qtbot.addWidget(main_win)
    try:
        assert main_win.memory_panel is not None
        assert main_win.tasks_panel is not None
        assert main_win.reminders_panel is not None

        # 1. Duplicate task confirmation & clearing due_at in TasksPanel
        main_win.tasks_panel.title_input.setText("Write release notes")
        main_win.tasks_panel.due_input.setText("tomorrow at 4 PM")
        main_win.tasks_panel.create_button.click()
        assert len(h.task_svc.search_tasks("Write release notes")) == 1

        # Clear existing due_at via UI update
        main_win.tasks_panel.task_list.setCurrentRow(0)
        main_win.tasks_panel.due_input.clear()
        main_win.tasks_panel.update_button.click()
        refreshed_task = h.task_svc.search_tasks("Write release notes")[0]
        assert refreshed_task.due_at is None

        # Duplicate task prompt: No cancels, Yes allows duplicate
        main_win.tasks_panel.title_input.setText("Write release notes")
        main_win.tasks_panel.set_confirm_callback(lambda _t, _m: False)
        main_win.tasks_panel.create_button.click()
        assert len(h.task_svc.search_tasks("Write release notes")) == 1
        assert "cancelled" in main_win.tasks_panel.status_label.text().lower()

        main_win.tasks_panel.set_confirm_callback(lambda _t, _m: True)
        main_win.tasks_panel.create_button.click()
        assert len(h.task_svc.search_tasks("Write release notes")) == 2

        # 2. Pagination across >50 tasks in TasksPanel
        for idx in range(52):
            h.task_svc.create_task(f"Paginated task {idx:02d}")
        main_win.tasks_panel.refresh()
        assert main_win.tasks_panel.task_list.count() == 50
        assert not main_win.tasks_panel.prev_page_button.isEnabled()
        assert main_win.tasks_panel.next_page_button.isEnabled()
        assert "page 1" in main_win.tasks_panel.list_info_label.text().lower()

        main_win.tasks_panel.next_page_button.click()
        assert main_win.tasks_panel.task_list.count() == 4
        assert main_win.tasks_panel.prev_page_button.isEnabled()
        assert not main_win.tasks_panel.next_page_button.isEnabled()
        assert "page 2" in main_win.tasks_panel.list_info_label.text().lower()

        main_win.tasks_panel.prev_page_button.click()
        assert main_win.tasks_panel.task_list.count() == 50

        # 3. NexaError handling across MemoryPanel, TasksPanel, and RemindersPanel slots
        def _raise_storage(*_a: object, **_kw: object) -> object:
            raise StorageError("Simulated DB lock")

        main_win.tasks_panel.task_list.setCurrentRow(0)
        main_win.tasks_panel.set_confirm_callback(lambda _t, _m: True)
        monkeypatch.setattr(h.task_svc, "cancel_task", _raise_storage)  # type: ignore[attr-defined]
        main_win.tasks_panel.cancel_button.click()
        assert "Simulated DB lock" in main_win.tasks_panel.status_label.text()

        monkeypatch.setattr(h.task_svc, "delete_task", _raise_storage)  # type: ignore[attr-defined]
        main_win.tasks_panel.delete_button.click()
        assert "Simulated DB lock" in main_win.tasks_panel.status_label.text()

        h.rem_svc.create_reminder("Backup reminder", "tomorrow at 9 AM")
        main_win.reminders_panel.refresh()
        main_win.reminders_panel.reminder_list.setCurrentRow(0)
        main_win.reminders_panel.set_confirm_callback(lambda _t, _m: True)
        monkeypatch.setattr(h.rem_svc, "cancel_reminder", _raise_storage)  # type: ignore[attr-defined]
        main_win.reminders_panel.dismiss_button.click()
        assert "Simulated DB lock" in main_win.reminders_panel.status_label.text()

        monkeypatch.setattr(h.rem_svc, "delete_reminder", _raise_storage)  # type: ignore[attr-defined]
        main_win.reminders_panel.delete_button.click()
        assert "Simulated DB lock" in main_win.reminders_panel.status_label.text()

        monkeypatch.setattr(h.rem_svc, "list_reminders", _raise_storage)  # type: ignore[attr-defined]
        main_win.reminders_panel.refresh()
        assert "Simulated DB lock" in main_win.reminders_panel.status_label.text()

        monkeypatch.setattr(h.mem_svc, "list_memories", _raise_storage)  # type: ignore[attr-defined]
        main_win.memory_panel.refresh()
        assert "Simulated DB lock" in main_win.memory_panel.status_label.text()
    finally:
        main_win.prepare_for_quit()
        main_win.close()
        h.db.close()


def test_activity_execution_vs_task_creation_routing_and_poisoned_llm_guards(
    tmp_path: Path,
    monkeypatch: object,
) -> None:
    import json

    h = _build_full_harness(tmp_path)
    try:
        # 1. Execution/activity requests always route to CHAT and create ZERO tasks
        activity_prompts = (
            "Teach me Python",
            "Explain DBMS",
            "Explain machine learning",
            "Write a prime number program",
            "Write a Python program for prime numbers",
            "Help me prepare for placements",
            "Debug my code",
            "Summarize this topic",
            "Start teaching me SQL",
        )
        for prompt in activity_prompts:
            res = h.controller.route_user_input(prompt, use_llm=True)
            assert res.kind == IntentKind.CHAT, f"Expected CHAT for {prompt!r}, got {res}"

        # Even if local LLM ignores system prompt and proposes create_task/create_reminder
        # or invents a fake webpage URL, IntentRouter forces CHAT without creating a task
        router = h.controller.intent_router
        assert router is not None
        poisoned_payloads = [
            (
                "Teach me Python",
                {
                    "intent": "create_task",
                    "arguments": {"title": "Teach me Python"},
                    "confidence": 0.96,
                },
            ),
            (
                "Help me prepare for placements",
                {
                    "intent": "create_reminder",
                    "arguments": {"title": "Prepare for placements", "remind_at": "at 6 PM"},
                    "confidence": 0.94,
                },
            ),
            (
                "Summarize this topic",
                {
                    "intent": "summarize_webpage",
                    "arguments": {"url": "https://example.com/topic"},
                    "confidence": 0.92,
                },
            ),
        ]
        for user_text, payload in poisoned_payloads:
            monkeypatch.setattr(  # type: ignore[attr-defined]
                router,
                "_classify_with_llm",
                lambda _u, cancel_event=None, p=payload: json.dumps(p),
            )
            guarded = router._validate_payload(
                payload,
                source="text",
                source_path="llm",
                user_confirmed=False,
                user_text=user_text,
            )
            assert guarded.kind == IntentKind.CHAT

        assert h.task_svc.list_tasks() == []
        assert h.rem_svc.list_reminders() == []

        # 2. Explicit task/reminder creation & management commands work cleanly
        c1 = h.controller.route_user_input("Create a task to learn Python tomorrow", use_llm=False)
        assert c1.kind == IntentKind.ACTION and c1.request is not None
        assert c1.request.action_name == "create_task"
        ex_c1 = h.controller.execute_automation_action(c1.request)
        assert ex_c1.execution_status == ExecutionStatus.SUCCESS
        assert len(h.task_svc.list_tasks()) == 1

        c2 = h.controller.route_user_input("Schedule studying DBMS at 6 PM", use_llm=False)
        assert c2.kind == IntentKind.ACTION and c2.request is not None
        assert c2.request.action_name == "create_task"

        r1 = h.controller.route_user_input("Remind me to study SQL tomorrow at 6 PM", use_llm=False)
        assert r1.kind == IntentKind.ACTION and r1.request is not None
        assert r1.request.action_name == "create_reminder"
        ex_r1 = h.controller.execute_automation_action(r1.request)
        assert ex_r1.execution_status == ExecutionStatus.SUCCESS
        assert len(h.rem_svc.list_reminders()) == 1

        listed = h.controller.route_user_input("Show my pending tasks", use_llm=False)
        assert listed.request is not None and listed.request.action_name == "list_tasks"
        ex_list = h.controller.execute_automation_action(listed.request)
        assert "learn Python" in ex_list.message

        comp = h.controller.route_user_input("Complete my Python task", use_llm=False)
        assert comp.request is not None and comp.request.action_name == "complete_task"
        ex_comp = h.controller.execute_automation_action(comp.request)
        assert ex_comp.execution_status == ExecutionStatus.SUCCESS
        assert h.task_svc.list_tasks()[0].status == "completed"

        assign = h.task_svc.create_task("Submit assignment").task
        assert assign is not None
        mark_r = h.controller.route_user_input("Mark my assignment as completed", use_llm=False)
        assert mark_r.request is not None and mark_r.request.action_name == "complete_task"
        assert (
            h.controller.execute_automation_action(mark_r.request).execution_status
            == ExecutionStatus.SUCCESS
        )

        # Delete cancelled task resolves by status when searched as "cancelled"
        to_cancel = h.task_svc.create_task("Old draft task").task
        assert to_cancel is not None
        h.task_svc.cancel_task(to_cancel.id, user_confirmed=True)
        del_r = h.controller.route_user_input("Delete my cancelled task", use_llm=False)
        assert del_r.request is not None and del_r.request.action_name == "delete_task"
        assert del_r.requires_confirmation is True
        ex_del = h.controller.execute_automation_action(del_r.request, user_confirmed=True)
        assert ex_del.execution_status == ExecutionStatus.SUCCESS

        # 3. Ambiguous commands ask for clarification rather than guessing
        for ambig_prompt in (
            "Update my Python task",
            "Remind me to complete my assignment",
            "Delete task",
        ):
            ambig = h.controller.route_user_input(ambig_prompt, use_llm=False)
            assert ambig.kind == IntentKind.CLARIFY
            assert ambig.clarification_question
    finally:
        h.db.close()


def test_main_chat_and_quick_chat_execute_activities_without_creating_tasks_or_duplicates(
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    h = _build_full_harness(tmp_path)
    main_win = MainWindow(
        h.controller,
        coordinator=h.ui_coord,
        voice_manager=h.voice_mgr,  # type: ignore[arg-type]
        task_service=h.task_svc,
        reminder_service=h.rem_svc,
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
    quick_chat.show_near_anchor(QRect(420, 420, 96, 96))

    try:
        # 1. Main Chat activity requests stream Ollama answers, speak TTS, and create ZERO tasks
        for activity in ("Teach me Python", "Explain DBMS", "Write a prime number program"):
            main_win.input_edit.setPlainText(activity)
            main_win.send_button.click()
            qtbot.waitUntil(
                lambda: not main_win._is_streaming and not h.ui_coord.is_busy, timeout=3000
            )

        # 2. Quick Chat activity request also streams AI answer without creating tasks
        quick_chat.input_edit.setPlainText("Help me prepare for placements")
        quick_chat.send_button.click()
        qtbot.waitUntil(
            lambda: not quick_chat._is_streaming_local and not h.ui_coord.is_busy, timeout=3000
        )

        assert h.task_svc.list_tasks() == []
        assert h.rem_svc.list_reminders() == []
        assert main_win.tasks_panel is not None
        assert main_win.tasks_panel.task_list.count() == 0
        assert main_win.workspace_stack.currentIndex() == 0

        conv = h.controller.list_conversations(limit=1)[0]
        msgs = h.controller.get_messages(conv.id, limit=50)
        assert [m.role for m in msgs] == [
            "user",
            "assistant",
            "user",
            "assistant",
            "user",
            "assistant",
            "user",
            "assistant",
        ]
        assert all(m.content == "Normal reply." for m in msgs if m.role == "assistant")
        assert len(h.voice_mgr.spoken) > 0

        # 3. Explicit task creation refreshes TasksPanel without duplicating tasks
        main_win.input_edit.setPlainText("Create a task to learn Python tomorrow")
        main_win.send_button.click()
        qtbot.waitUntil(lambda: not main_win._is_streaming and not h.ui_coord.is_busy, timeout=3000)
        assert len(h.task_svc.list_tasks()) == 1
        assert main_win.tasks_panel.task_list.count() == 1
        assert main_win.tasks_panel.task_list.item(0).text().find("learn Python") >= 0

        # 4. Reminder & task completion in Quick Chat + Main Chat work cleanly
        quick_chat.input_edit.setPlainText("Remind me to study SQL tomorrow at 6 PM")
        quick_chat.send_button.click()
        qtbot.waitUntil(
            lambda: not quick_chat._is_streaming_local and not h.ui_coord.is_busy, timeout=3000
        )
        assert len(h.rem_svc.list_reminders()) == 1

        main_win.input_edit.setPlainText("Complete my Python task")
        main_win.send_button.click()
        qtbot.waitUntil(lambda: not main_win._is_streaming and not h.ui_coord.is_busy, timeout=3000)
        assert h.task_svc.list_tasks()[0].status == "completed"
    finally:
        quick_chat.shutdown()
        quick_chat.close()
        main_win.prepare_for_quit()
        main_win.close()
        h.db.close()
