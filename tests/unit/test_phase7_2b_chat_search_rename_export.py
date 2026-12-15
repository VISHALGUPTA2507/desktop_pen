"""Tests for Phase 7.2B: conversation search, rename, and confirmed chat export."""

from __future__ import annotations

import os
import threading
from pathlib import Path

import pytest
from PySide6.QtCore import QRect
from PySide6.QtWidgets import QDialog
from pytestqt.qtbot import QtBot

from nexa.ai.base import AIHealthStatus, AIRequestOptions, AIStreamChunk, ChatMessage
from nexa.ai.context_builder import ContextBuilder
from nexa.ai.manager import ProviderManager
from nexa.automation.coordinator import AutomationCoordinator
from nexa.automation.intent_router import IntentKind, IntentRouter
from nexa.automation.models import ActionRequest, ApprovalStatus, ExecutionStatus
from nexa.core.chat_controller import ChatController
from nexa.core.config import AIConfig, AppConfig, AutomationConfig
from nexa.core.exceptions import AutomationError, ValidationError
from nexa.security.permissions import PermissionGate
from nexa.storage.db import DatabaseManager
from nexa.storage.repositories import AuditLogRepository, ConversationRepository
from nexa.ui.automation_dialog import AutomationConfirmationDialog
from nexa.ui.companion.coordinator import CompanionCoordinator
from nexa.ui.companion.quick_chat_popup import QuickChatPopup
from nexa.ui.companion.state_machine import MascotStateMachine
from nexa.ui.main_window import MainWindow


class _StubChatAI:
    @property
    def provider_name(self) -> str:
        return "stub-chat"

    def health_check(self, model: str) -> AIHealthStatus:
        return AIHealthStatus(True, self.provider_name, model, True, "OK")

    def list_models(self) -> list[str]:
        return ["qwen2.5:1.5b"]

    def chat(
        self,
        messages: list[ChatMessage],
        options: AIRequestOptions,
        cancel_event: threading.Event | None = None,
    ) -> str:
        return '{"intent": "chat", "arguments": {}, "confidence": 0.95}'

    def chat_stream(
        self,
        messages: list[ChatMessage],
        options: AIRequestOptions,
        cancel_event: threading.Event | None = None,
    ) -> object:
        yield AIStreamChunk(content="Quick reply.", done=True)


def _build_harness(
    tmp_path: Path,
    *,
    approved_roots: tuple[Path, ...] | None = None,
) -> tuple[
    AppConfig,
    DatabaseManager,
    ConversationRepository,
    AuditLogRepository,
    IntentRouter,
    AutomationCoordinator,
    ChatController,
]:
    data_dir = tmp_path / "data"
    root_docs = tmp_path / "approved_docs"
    root_docs.mkdir(parents=True, exist_ok=True)
    roots = approved_roots if approved_roots is not None else (root_docs,)

    cfg = AppConfig(
        data_dir=data_dir,
        ai=AIConfig(provider_name="stub-chat"),
    )
    auto_cfg = AutomationConfig(
        approved_roots=roots,
        screenshots_dir=data_dir / "screenshots",
    )
    db = DatabaseManager(cfg.storage.db_path)
    db.initialize()
    conv_repo = ConversationRepository(db)
    audit_repo = AuditLogRepository(db)
    mgr = ProviderManager(default_provider="stub-chat")
    mgr.register(_StubChatAI(), set_active=True)
    gate = PermissionGate(allow_system_actions=True)
    router = IntentRouter(mgr, cfg.ai, auto_cfg, gate)
    coord = AutomationCoordinator(
        auto_cfg,
        gate,
        audit_repo,
        conversation_repository=conv_repo,
    )
    ctrl = ChatController(
        mgr,
        conv_repo,
        ContextBuilder(),
        cfg.ai,
        intent_router=router,
        automation_coordinator=coord,
    )
    return cfg, db, conv_repo, audit_repo, router, coord, ctrl


def test_conversation_search_wildcard_escaping_bounds_and_rename_validation(
    tmp_path: Path,
) -> None:
    _, db, conv_repo, _, _, _, ctrl = _build_harness(tmp_path)
    try:
        c1 = ctrl.create_conversation("100% Python Study")
        ctrl.save_user_message(c1.id, "Explain decorators cleanly")

        c2 = ctrl.create_conversation("1000 ML Notes")
        ctrl.save_user_message(c2.id, "foo_bar matrix multiplication")

        c3 = ctrl.create_conversation("General Chat")
        ctrl.save_user_message(c3.id, "fooxbar placeholder text")

        # 1. LIKE wildcards '%' and '_' must match literally, not as wildcards
        pct_hits = ctrl.search_conversations("100%")
        assert [c.id for c in pct_hits] == [c1.id]

        underscore_hits = ctrl.search_conversations("foo_bar")
        assert [c.id for c in underscore_hits] == [c2.id]

        # 2. Message-body search matches across conversations
        body_hits = ctrl.search_conversations("decorators")
        assert [c.id for c in body_hits] == [c1.id]

        # 3. Empty query falls back to normal bounded list
        assert len(ctrl.search_conversations("   ", limit=2)) == 2

        with pytest.raises(ValidationError):
            ctrl.search_conversations("bad\x00query")

        # 4. Rename sanitizes whitespace/control chars and enforces 120-char limit
        renamed = ctrl.rename_conversation(c1.id, "  Python\tStudy\nGuide  ")
        assert renamed.title == "Python Study Guide"
        assert conv_repo.get_conversation(c1.id).title == "Python Study Guide"  # type: ignore[union-attr]

        exact_120 = "A" * 120
        assert ctrl.rename_conversation(c1.id, exact_120).title == exact_120

        with pytest.raises(ValidationError):
            ctrl.rename_conversation(c1.id, "A" * 121)

        with pytest.raises(ValidationError):
            ctrl.rename_conversation(c1.id, "   \t  ")

        with pytest.raises(ValidationError):
            ctrl.rename_conversation(99999, "Missing")
    finally:
        db.close()


def test_export_chat_security_permissions_overwrite_and_dialog_escaping(
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    cfg, db, conv_repo, audit_repo, router, coord, ctrl = _build_harness(tmp_path)
    approved_dir = tmp_path / "approved_docs"
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    try:
        conv = ctrl.create_conversation("<b>Neural</b> Study")
        ctrl.save_user_message(conv.id, "Explain RNN briefly.")
        ctrl.save_assistant_message(conv.id, "RNNs process sequential data with hidden state.")

        # 1. Security rejections through IntentRouter
        bad_paths = [
            f"Export chat to {outside_dir / 'leak.md'}",
            "Export chat to C:\\Windows\\System32\\hack.md",
            f"Export chat to {approved_dir / '..' / 'outside' / 'trav.md'}",
            f"Export chat to {approved_dir / 'bad.html'}",
            f"Export chat to {approved_dir / 'bad.exe'}",
            f"Export chat to {approved_dir / 'noext'}",
        ]
        for cmd in bad_paths:
            rej = router.route(cmd, use_llm=False)
            assert rej.kind == IntentKind.REJECTED, cmd

        # Format mismatch rejected
        fmt_bad = router.validate_proposed_action(
            "export_chat",
            {"path": str(approved_dir / "notes.md"), "format": "txt"},
        )
        assert fmt_bad.kind == IntentKind.REJECTED

        # Symlink escape rejected when symlink creation is permitted on host
        link_path = approved_dir / "escape_link"
        try:
            os.symlink(outside_dir, link_path, target_is_directory=True)
        except OSError:
            pass
        else:
            sym_rej = router.validate_proposed_action(
                "export_chat",
                {"path": str(link_path / "out.md")},
            )
            assert sym_rej.kind == IntentKind.REJECTED

        # 2. Level 2 confirmation required (direct unconfirmed coordinator call denied)
        md_target = approved_dir / "study_notes.md"
        unconf_req = ActionRequest(
            action_name="export_chat",
            target=str(md_target),
            params={"path": str(md_target), "conversation_id": conv.id, "format": "md"},
        )
        denied = coord.execute_request(unconf_req, user_confirmed=False)
        assert denied.approval_status == ApprovalStatus.DENIED
        assert denied.execution_status == ExecutionStatus.REJECTED
        assert not md_target.exists()

        # 3. Dialog escapes dynamic HTML characters
        xss_req = ActionRequest(
            action_name="export_chat",
            target=str(approved_dir / "<img src=x onerror=1>.md"),
            params={
                "path": str(approved_dir / "<img src=x onerror=1>.md"),
                "format": "md",
                "conversation_id": conv.id,
            },
        )
        dlg = AutomationConfirmationDialog(xss_req, denied.tier)
        qtbot.addWidget(dlg)
        assert "&lt;img src=x onerror=1&gt;" in dlg.target_label.text()
        assert "<img " not in dlg.target_label.text()

        # 4. Approved Markdown & TXT exports succeed atomically without local path/DB leakage
        md_route = router.route(f"Export chat #{conv.id} to {md_target}", use_llm=False)
        assert md_route.kind == IntentKind.ACTION and md_route.request is not None
        assert md_route.requires_confirmation is True
        md_res = coord.execute_request(md_route.request, user_confirmed=True)
        assert md_res.execution_status == ExecutionStatus.SUCCESS
        assert md_target.exists()
        assert list(approved_dir.glob("*.nexa_part")) == []
        md_body = md_target.read_text(encoding="utf-8")
        assert "# <b>Neural</b> Study" in md_body
        assert "Explain RNN briefly." in md_body
        assert "RNNs process sequential data" in md_body
        assert str(cfg.data_dir) not in md_body
        assert str(cfg.storage.db_path) not in md_body

        txt_target = approved_dir / "study_notes.txt"
        txt_route = router.validate_proposed_action(
            "export_chat",
            {"path": str(txt_target), "conversation_id": conv.id, "format": "txt"},
        )
        assert txt_route.request is not None
        txt_res = coord.execute_request(txt_route.request, user_confirmed=True)
        assert txt_res.execution_status == ExecutionStatus.SUCCESS
        txt_body = txt_target.read_text(encoding="utf-8")
        assert "Title: <b>Neural</b> Study" in txt_body
        assert "[You |" in txt_body and "[NEXA |" in txt_body

        # 5. Strict no-overwrite protection
        overwrite_req = ActionRequest(
            action_name="export_chat",
            target=str(md_target),
            params={"path": str(md_target), "conversation_id": conv.id, "format": "md"},
        )
        ow_res = coord.execute_request(overwrite_req, user_confirmed=True)
        assert ow_res.execution_status == ExecutionStatus.FAILED
        assert "already exists" in ow_res.message.lower()
        assert md_target.read_text(encoding="utf-8") == md_body

        # 6. Pre-cancelled export cleans up / never writes target
        cancel_ev = threading.Event()
        cancel_ev.set()
        cancel_target = approved_dir / "cancelled.md"
        cancel_req = ActionRequest(
            action_name="export_chat",
            target=str(cancel_target),
            params={"path": str(cancel_target), "conversation_id": conv.id, "format": "md"},
        )
        cancel_res = coord.execute_request(cancel_req, user_confirmed=True, cancel_event=cancel_ev)
        assert cancel_res.execution_status == ExecutionStatus.CANCELLED
        assert not cancel_target.exists()
        assert list(approved_dir.glob("*.nexa_part")) == []

        # Direct SafeFileService check also refuses overwrite
        with pytest.raises(AutomationError, match="already exists"):
            coord.file_service.write_new_text_file(str(txt_target), "clobber")

        assert len(audit_repo.list_recent(limit=20)) >= 4
    finally:
        db.close()


def test_sidebar_search_rename_export_cancellation_and_quick_chat_sync(
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import nexa.ui.automation_turn as aturn

    _, db, conv_repo, audit_repo, _, _, ctrl = _build_harness(tmp_path)
    approved_dir = tmp_path / "approved_docs"

    c1 = ctrl.create_conversation("100% SQL Notes")
    ctrl.save_user_message(c1.id, "Explain primary keys")
    ctrl.save_assistant_message(c1.id, "Primary keys uniquely identify rows.")

    c2 = ctrl.create_conversation("Python Prep")
    ctrl.save_user_message(c2.id, "List comprehension example")

    ui_coord = CompanionCoordinator(MascotStateMachine())
    export_dest = approved_dir / "exported_sql.md"
    cancelled_dest = approved_dir / "declined_export.md"
    chosen_exports = [str(cancelled_dest), str(export_dest)]
    decisions = [QDialog.DialogCode.Rejected, QDialog.DialogCode.Accepted]

    main_win = MainWindow(
        ctrl,
        coordinator=ui_coord,
        auto_check_health=False,
        rename_callback=lambda _cur: "SQL Study Guide",
        export_path_callback=lambda _default: chosen_exports.pop(0),
    )
    quick_chat = QuickChatPopup(ctrl, ui_coord)
    qtbot.addWidget(main_win)
    qtbot.addWidget(quick_chat)
    quick_chat.show_near_anchor(QRect(200, 200, 90, 90))

    monkeypatch.setattr(
        aturn.AutomationConfirmationDialog,
        "exec",
        lambda _self: decisions.pop(0),
    )

    try:
        # 1. Sidebar wildcard-safe search filters accurately and clears cleanly
        assert main_win.conversation_list.count() == 2
        main_win.conversation_search_input.setText("100%")
        assert main_win.conversation_list.count() == 1
        assert main_win.conversation_list.item(0).text() == "100% SQL Notes"

        # Select filtered item and clear search
        main_win.conversation_list.setCurrentRow(0)
        main_win.conversation_search_input.clear()
        assert main_win.conversation_list.count() == 2

        # 2. Rename active conversation updates sidebar, header, SQLite, and preserves QuickChat
        main_win.rename_chat_button.click()
        assert main_win.chat_title_label.text() == "SQL Study Guide"
        assert conv_repo.get_conversation(c1.id).title == "SQL Study Guide"  # type: ignore[union-attr]

        # 3. Cancelled Export creates no file and records DENIED audit (refreshed in ActivityPanel)
        main_win.export_chat_button.click()
        qtbot.waitUntil(
            lambda: (
                not main_win._is_streaming
                and not ui_coord.is_busy
                and not main_win.activity_panel.is_loading
            ),  # type: ignore[union-attr]
            timeout=3000,
        )
        assert not cancelled_dest.exists()
        audits = audit_repo.list_recent(limit=5)
        assert audits[0].action_name == "export_chat"
        assert audits[0].approval_status == ApprovalStatus.DENIED.value

        # 4. Approved Export creates file cleanly
        main_win.export_chat_button.click()
        qtbot.waitUntil(
            lambda: (
                not main_win._is_streaming
                and not ui_coord.is_busy
                and not main_win.activity_panel.is_loading
            ),  # type: ignore[union-attr]
            timeout=3000,
        )
        assert export_dest.exists()
        exported_text = export_dest.read_text(encoding="utf-8")
        assert "# SQL Study Guide" in exported_text
        assert "Primary keys uniquely identify rows." in exported_text

        # 5. Quick Chat remains synchronized with the renamed conversation
        quick_chat.input_edit.setPlainText("Hi")
        quick_chat.send_button.click()
        qtbot.waitUntil(
            lambda: not quick_chat._is_streaming_local and not ui_coord.is_busy,
            timeout=3000,
        )
        msgs = ctrl.get_messages(c1.id, limit=20)
        assert any(m.content == "Hi" for m in msgs)
        assert any(m.content == "Quick reply." for m in msgs)
    finally:
        quick_chat.shutdown()
        quick_chat.close()
        main_win.prepare_for_quit()
        main_win.close()
        db.close()
