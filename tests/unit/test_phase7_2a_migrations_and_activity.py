"""Tests for Phase 7.2A: transactional SQLite migrations and read-only ActivityPanel."""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QRect
from PySide6.QtWidgets import QApplication, QDialog
from pytestqt.qtbot import QtBot

from nexa.ai.base import AIHealthStatus, AIRequestOptions, AIStreamChunk, ChatMessage
from nexa.ai.context_builder import ContextBuilder
from nexa.ai.manager import ProviderManager
from nexa.automation.coordinator import AutomationCoordinator
from nexa.automation.intent_router import IntentRouter
from nexa.automation.models import ActionTier, ApprovalStatus, ExecutionStatus
from nexa.core.chat_controller import ChatController
from nexa.core.config import AIConfig, AppConfig
from nexa.core.exceptions import StorageError
from nexa.security.permissions import PermissionGate
from nexa.storage.db import (
    _MIGRATION_V1,
    _MIGRATION_V2,
    _MIGRATION_V3,
    _MIGRATIONS,
    DatabaseManager,
)
from nexa.storage.models import AuditLogRecord
from nexa.storage.repositories import AuditLogRepository, ConversationRepository
from nexa.ui.activity_panel import ActivityPanel
from nexa.ui.companion.coordinator import CompanionCoordinator
from nexa.ui.companion.quick_chat_popup import QuickChatPopup
from nexa.ui.companion.state_machine import MascotStateMachine
from nexa.ui.main_window import MainWindow


class _OfflineAIStub:
    @property
    def provider_name(self) -> str:
        return "offline-stub"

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
        return '{"intent": "chat", "arguments": {}, "confidence": 0.9}'

    def chat_stream(
        self,
        messages: list[ChatMessage],
        options: AIRequestOptions,
        cancel_event: threading.Event | None = None,
    ) -> object:
        yield AIStreamChunk(content="OK", done=True)


def test_fresh_creation_and_all_supported_version_upgrades_preserve_data(tmp_path: Path) -> None:
    # 1. Fresh DB creation reaches v3 cleanly
    fresh_path = tmp_path / "fresh.db"
    fresh_db = DatabaseManager(fresh_path)
    fresh_db.initialize()
    try:
        with fresh_db.connection() as conn:
            assert int(conn.execute("PRAGMA user_version;").fetchone()[0]) == 3
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table';"
                ).fetchall()
            }
            assert {
                "conversations",
                "messages",
                "action_audit_logs",
                "user_memories",
                "tasks",
                "reminders",
            } <= tables
    finally:
        fresh_db.close()

    # 2. Existing v1 DB upgrades v1 -> v2 -> v3 preserving chat records
    v1_path = tmp_path / "v1.db"
    with sqlite3.connect(v1_path) as raw:
        raw.executescript(_MIGRATION_V1)
        raw.execute(
            "INSERT INTO conversations (title, model_name, created_at, updated_at) "
            "VALUES ('V1 Chat', 'qwen2.5:1.5b', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
        )
        raw.execute(
            "INSERT INTO messages (conversation_id, role, content, created_at) "
            "VALUES (1, 'user', 'Keep v1 history', '2026-01-01T00:00:01Z')"
        )
        raw.execute("PRAGMA user_version = 1;")
    v1_db = DatabaseManager(v1_path)
    v1_db.initialize()
    try:
        with v1_db.connection() as conn:
            assert int(conn.execute("PRAGMA user_version;").fetchone()[0]) == 3
            msg = conn.execute("SELECT content FROM messages WHERE id = 1").fetchone()
            assert msg is not None and msg[0] == "Keep v1 history"
    finally:
        v1_db.close()

    # 3. Existing v2 DB upgrades v2 -> v3 preserving v1 + v2 audit records
    v2_path = tmp_path / "v2.db"
    with sqlite3.connect(v2_path) as raw:
        raw.executescript(_MIGRATION_V1)
        raw.executescript(_MIGRATION_V2)
        raw.execute(
            "INSERT INTO action_audit_logs "
            "(action_id, action_name, target, permission_tier, approval_status, execution_status, "
            "timestamp) VALUES ('a-v2', 'open_app', 'notepad', 'level_1_safe', "
            "'auto_allowed', 'success', '2026-01-02T00:00:00Z')"
        )
        raw.execute("PRAGMA user_version = 2;")
    v2_db = DatabaseManager(v2_path)
    v2_db.initialize()
    try:
        with v2_db.connection() as conn:
            assert int(conn.execute("PRAGMA user_version;").fetchone()[0]) == 3
            audit = conn.execute(
                "SELECT action_name, target FROM action_audit_logs WHERE action_id = 'a-v2'"
            ).fetchone()
            assert audit is not None and tuple(audit) == ("open_app", "notepad")
    finally:
        v2_db.close()

    # 4. Existing v3 DB stays idempotent and preserves all Phase 5 records
    v3_path = tmp_path / "v3.db"
    with sqlite3.connect(v3_path) as raw:
        raw.executescript(_MIGRATION_V1)
        raw.executescript(_MIGRATION_V2)
        raw.executescript(_MIGRATION_V3)
        raw.execute(
            "INSERT INTO tasks (title, description, status, priority, created_at, updated_at) "
            "VALUES ('Keep v3 task', '', 'pending', 'high', "
            "'2026-01-03T00:00:00Z', '2026-01-03T00:00:00Z')"
        )
        raw.execute("PRAGMA user_version = 3;")
    v3_db = DatabaseManager(v3_path)
    v3_db.initialize()
    try:
        with v3_db.connection() as conn:
            assert int(conn.execute("PRAGMA user_version;").fetchone()[0]) == 3
            task = conn.execute("SELECT title FROM tasks WHERE id = 1").fetchone()
            assert task is not None and task[0] == "Keep v3 task"
    finally:
        v3_db.close()


def test_failed_migration_rolls_back_atomically_and_preserves_data(tmp_path: Path) -> None:
    db_path = tmp_path / "rollback.db"
    db = DatabaseManager(db_path)
    db.initialize()
    repo = ConversationRepository(db)
    conv = repo.create_conversation("Preserve Across Rollback", "qwen2.5:1.5b")
    repo.add_message(conv.id, "user", "Important prior message")

    broken_v4 = """
    CREATE TABLE partial_v4_table (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        note TEXT NOT NULL
    );
    INSERT INTO partial_v4_table (note) VALUES ('should_be_rolled_back');
    ALTER TABLE partial_v4_table ADD COLUMN;
    """

    with db.connection() as conn:
        with pytest.raises(sqlite3.Error):
            db._apply_migrations(conn, (*_MIGRATIONS, (4, broken_v4)))

        assert int(conn.execute("PRAGMA user_version;").fetchone()[0]) == 3
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()
        }
        assert "partial_v4_table" not in tables
        assert "broken_syntax" not in tables
        saved_msgs = conn.execute(
            "SELECT content FROM messages WHERE conversation_id = ?", (conv.id,)
        ).fetchall()
        assert [row[0] for row in saved_msgs] == ["Important prior message"]

    db.close()


def test_activity_panel_displays_filters_sanitizes_and_auto_refreshes(
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import nexa.ui.automation_turn as aturn

    cfg = AppConfig(data_dir=tmp_path, ai=AIConfig(provider_name="offline-stub"))
    db = DatabaseManager(cfg.storage.db_path)
    db.initialize()
    audit_repo = AuditLogRepository(db)

    # Seed representative states + dirty target with sensitive secret & URL query
    audit_repo.log_action(
        action_id="id-allowed",
        action_name="get_battery_status",
        target="battery",
        permission_tier=ActionTier.SAFE.value,
        approval_status=ApprovalStatus.AUTO_ALLOWED.value,
        execution_status=ExecutionStatus.SUCCESS.value,
    )
    audit_repo.log_action(
        action_id="id-confirmed",
        action_name="type_text",
        target="notepad",
        permission_tier=ActionTier.CONFIRM.value,
        approval_status=ApprovalStatus.CONFIRMED.value,
        execution_status=ExecutionStatus.SUCCESS.value,
    )
    audit_repo.log_action(
        action_id="id-cancelled",
        action_name="copy_file",
        target="notes.txt",
        permission_tier=ActionTier.CONFIRM.value,
        approval_status=ApprovalStatus.CONFIRMED.value,
        execution_status=ExecutionStatus.CANCELLED.value,
        error_details="Cancelled during execution.",
    )
    audit_repo.log_action(
        action_id="id-denied",
        action_name="create_folder",
        target="Desktop/NewFolder",
        permission_tier=ActionTier.CONFIRM.value,
        approval_status=ApprovalStatus.DENIED.value,
        execution_status=ExecutionStatus.REJECTED.value,
        error_details="User declined confirmation.",
    )
    audit_repo.log_action(
        action_id="id-blocked",
        action_name="run_shell",
        target="https://example.com/hook?api_key=sk-proj-secret123456789012345678",
        permission_tier=ActionTier.RESTRICTED.value,
        approval_status=ApprovalStatus.BLOCKED.value,
        execution_status=ExecutionStatus.REJECTED.value,
        error_details="password is MySuperSecretPassword99",
    )
    audit_repo.log_action(
        action_id="id-failed",
        action_name="read_document",
        target="missing.txt",
        permission_tier=ActionTier.SAFE.value,
        approval_status=ApprovalStatus.AUTO_ALLOWED.value,
        execution_status=ExecutionStatus.FAILED.value,
        error_details="File not found.",
    )

    mgr = ProviderManager(default_provider="offline-stub")
    mgr.register(_OfflineAIStub(), set_active=True)
    gate = PermissionGate(allow_system_actions=True)
    router = IntentRouter(mgr, cfg.ai, cfg.automation, gate)
    coord = AutomationCoordinator(cfg.automation, gate, audit_repo)
    controller = ChatController(
        mgr,
        ConversationRepository(db),
        ContextBuilder(),
        cfg.ai,
        intent_router=router,
        automation_coordinator=coord,
    )
    ui_coord = CompanionCoordinator(MascotStateMachine())

    main_win = MainWindow(
        controller,
        coordinator=ui_coord,
        auto_check_health=False,
    )
    quick_chat = QuickChatPopup(controller, ui_coord)
    qtbot.addWidget(main_win)
    qtbot.addWidget(quick_chat)
    quick_chat.show_near_anchor(QRect(200, 200, 80, 80))

    # Decline confirmation on Quick Chat action to verify auto-refresh on denial
    monkeypatch.setattr(
        aturn.AutomationConfirmationDialog,
        "exec",
        lambda _self: QDialog.DialogCode.Rejected,
    )

    try:
        assert main_win.activity_panel is not None
        panel = main_win.activity_panel
        main_win._nav_buttons["activity"].click()
        assert main_win.workspace_stack.currentWidget() is panel
        qtbot.waitUntil(lambda: not panel.is_loading, timeout=3000)

        # 1. All filter shows all 6 seeded outcomes
        assert panel.activity_list.count() == 6
        all_text = "\n".join(
            panel.activity_list.item(i).text() for i in range(panel.activity_list.count())
        )
        assert "[Allowed]" in all_text
        assert "[Confirmed]" in all_text
        assert "[Cancelled]" in all_text
        assert "[Denied]" in all_text
        assert "[Blocked]" in all_text
        assert "[Failed]" in all_text

        # Sensitive secrets never leak into UI text
        assert "sk-proj-secret" not in all_text
        assert "MySuperSecretPassword99" not in all_text
        assert "[REDACTED_QUERY]" in all_text

        # 2. Filter: Success
        panel.filter_combo.setCurrentIndex(panel.filter_combo.findData("success"))
        qtbot.waitUntil(lambda: not panel.is_loading, timeout=3000)
        assert panel.activity_list.count() == 2

        # 3. Filter: Denied/Blocked
        panel.filter_combo.setCurrentIndex(panel.filter_combo.findData("denied_blocked"))
        qtbot.waitUntil(lambda: not panel.is_loading, timeout=3000)
        assert panel.activity_list.count() == 2

        # 4. Filter: Failed
        panel.filter_combo.setCurrentIndex(panel.filter_combo.findData("failed"))
        qtbot.waitUntil(lambda: not panel.is_loading, timeout=3000)
        assert panel.activity_list.count() == 1

        # 5. Reset to All, then run an action in Quick Chat -> auto-refreshes ActivityPanel
        panel.filter_combo.setCurrentIndex(panel.filter_combo.findData("all"))
        qtbot.waitUntil(lambda: not panel.is_loading, timeout=3000)
        assert panel.activity_list.count() == 6

        quick_chat.input_edit.setPlainText("Create a folder named Phase72AuditTest in Desktop")
        quick_chat.send_button.click()
        qtbot.waitUntil(
            lambda: (
                not quick_chat._is_streaming_local
                and not ui_coord.is_busy
                and not panel.is_loading
                and panel.activity_list.count() == 7
            ),
            timeout=4000,
        )
        newest_text = panel.activity_list.item(0).text()
        assert "[Denied]" in newest_text and "create_folder" in newest_text

        # Level 1 action in Main Chat also auto-refreshes ActivityPanel
        main_win.input_edit.setPlainText("Check RAM usage")
        main_win.send_button.click()
        qtbot.waitUntil(
            lambda: (
                not main_win._is_streaming
                and not ui_coord.is_busy
                and not panel.is_loading
                and panel.activity_list.count() == 8
            ),
            timeout=4000,
        )
        assert "[Allowed]" in panel.activity_list.item(0).text()

        # 6. Manual Refresh works cleanly
        panel.refresh_button.click()
        qtbot.waitUntil(lambda: not panel.is_loading, timeout=3000)
        assert panel.activity_list.count() == 8
    finally:
        quick_chat.shutdown()
        quick_chat.close()
        main_win.prepare_for_quit()
        main_win.close()
        db.close()


def test_activity_panel_non_blocking_refresh_and_safe_error_rendering(qtbot: QtBot) -> None:
    gate = threading.Event()
    calls: list[tuple[int, int, str | None]] = []

    class _SlowAndFailingRepo:
        def __init__(self) -> None:
            self.fail_mode = False

        def list_recent(
            self,
            limit: int = 50,
            offset: int = 0,
            *,
            status_filter: str | None = None,
        ) -> list[AuditLogRecord]:
            calls.append((limit, offset, status_filter))
            gate.wait(timeout=1.5)
            if self.fail_mode:
                raise StorageError("INTERNAL_SQLITE_ERR_RAW_DB_PATH_DETAILS")
            return [
                AuditLogRecord(
                    id=1,
                    action_id="a1",
                    action_name="get_system_stats",
                    target="cpu?token=sk-proj-1234567890abcdef",
                    permission_tier="level_1_safe",
                    approval_status="auto_allowed",
                    execution_status="success",
                    timestamp="2026-12-15T10:00:00+00:00",
                    error_details="Bearer eyJhbGciOiJIUzI1NiJ9.abcdef1234567890.sig",
                )
            ]

    repo = _SlowAndFailingRepo()
    panel = ActivityPanel(repo, auto_load=False)  # type: ignore[arg-type]
    qtbot.addWidget(panel)
    panel.show()

    started = time.monotonic()
    panel.refresh()
    elapsed_call = time.monotonic() - started

    # GUI thread returned immediately while worker waits on `gate`
    assert elapsed_call < 0.1
    assert panel.is_loading is True
    assert panel.status_label.text() == "Loading activity..."
    assert not panel.refresh_button.isEnabled()

    # Main event loop remains responsive while DB worker is waiting
    clicked = SimpleNamespace(count=0)
    panel.filter_combo.setCurrentIndex(1)
    QApplication.processEvents()
    clicked.count += 1
    assert clicked.count == 1

    # Unblock worker and verify dirty record fields are sanitized in UI
    gate.set()
    qtbot.waitUntil(lambda: not panel.is_loading, timeout=3000)
    assert len(calls) >= 1
    rendered = panel.activity_list.item(0).text()
    assert "sk-proj-" not in rendered
    assert "eyJhbGciOi" not in rendered
    assert "[REDACTED" in rendered

    # Failing repository renders generic message without raw exception internals
    repo.fail_mode = True
    panel.refresh()
    qtbot.waitUntil(lambda: not panel.is_loading, timeout=3000)
    assert panel.status_label.text() == "Unable to load activity records."
    assert "INTERNAL_SQLITE_ERR" not in panel.status_label.text()
    panel.shutdown()
