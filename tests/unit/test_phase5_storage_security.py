"""Stage 5.1 tests for SQLite v3 migration, Phase 5 repositories, and memory validator."""

from __future__ import annotations

import logging
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from nexa.core.exceptions import PermissionDeniedError, StorageError, ValidationError
from nexa.security.validators import validate_safe_memory_content
from nexa.storage.db import _MIGRATION_V1, _MIGRATION_V2, DatabaseManager
from nexa.storage.repositories import (
    AuditLogRepository,
    ConversationRepository,
    MemoryRepository,
    ReminderRepository,
    TaskRepository,
)


def test_fresh_v3_migration_creates_tables_indexes_and_constraints(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "fresh_v3.db")
    db.initialize()
    try:
        with db.connection() as conn:
            version = int(conn.execute("PRAGMA user_version;").fetchone()[0])
            assert version == 3

            tables = {
                str(row["name"])
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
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

            # CHECK constraint rejects invalid memory category
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    """
                    INSERT INTO user_memories (
                        memory_key, category, content, keywords, source,
                        confidence, created_at, updated_at
                    ) VALUES (
                        'k', 'invalid_cat', 'text', '', 'explicit',
                        1.0, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z'
                    )
                    """
                )
    finally:
        db.close()


def test_v2_to_v3_migration_preserves_data_and_is_idempotent(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_v2.db"
    raw = sqlite3.connect(db_path)
    with raw:
        raw.executescript(_MIGRATION_V1)
        raw.executescript(_MIGRATION_V2)
        raw.execute(
            "INSERT INTO conversations (id, title, model_name, created_at, updated_at) "
            "VALUES (1, 'Phase 4 Chat', 'qwen2.5:1.5b', "
            "'2026-06-01T00:00:00+00:00', '2026-06-01T00:00:00+00:00')"
        )
        raw.execute(
            "INSERT INTO messages (conversation_id, role, content, created_at) "
            "VALUES (1, 'user', 'Existing message preserved', '2026-06-01T00:00:00+00:00')"
        )
        raw.execute(
            "INSERT INTO action_audit_logs ("
            "action_id, action_name, target, permission_tier, "
            "approval_status, execution_status, timestamp"
            ") VALUES ("
            "'audit-v2-1', 'open_app', 'notepad', 'level_1_safe', "
            "'auto_allowed', 'success', '2026-06-01T00:00:00+00:00'"
            ")"
        )
        raw.execute("PRAGMA user_version = 2;")
    raw.close()

    first = DatabaseManager(db_path)
    first.initialize()
    first.close()

    # Re-open to verify migration idempotency
    second = DatabaseManager(db_path)
    second.initialize()
    try:
        with second.connection() as conn:
            assert int(conn.execute("PRAGMA user_version;").fetchone()[0]) == 3

        conv_repo = ConversationRepository(second)
        audit_repo = AuditLogRepository(second)
        assert conv_repo.list_conversations()[0].title == "Phase 4 Chat"
        assert [m.content for m in conv_repo.list_messages(1)] == ["Existing message preserved"]
        assert audit_repo.get_by_action_id("audit-v2-1") is not None
    finally:
        second.close()


def test_memory_repository_crud_search_and_unique_key(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "mem.db")
    db.initialize()
    repo = MemoryRepository(db)
    try:
        rec = repo.create_memory(
            memory_key="Preference.Editor",
            category="preference",
            content="User prefers VS Code for Python",
            keywords="editor ide vscode python",
            source="explicit",
        )
        assert rec.memory_key == "preference.editor"
        assert rec.last_used_at is None

        # Unique memory_key constraint enforced
        with pytest.raises(StorageError, match="Duplicate memory_key"):
            repo.create_memory(
                memory_key="preference.editor",
                category="preference",
                content="Duplicate key",
            )

        updated = repo.update_memory(
            rec.id,
            content="User prefers VS Code with Ruff",
            keywords="editor vscode ruff",
        )
        assert updated is not None
        assert updated.content == "User prefers VS Code with Ruff"

        repo.touch_last_used(rec.id)
        fetched = repo.get_by_key("preference.editor")
        assert fetched is not None
        assert fetched.last_used_at is not None

        assert len(repo.search_memories("Ruff")) == 1
        assert len(repo.search_memories("Ruff", category="project")) == 0
        assert len(repo.list_memories(limit=10)) == 1

        assert repo.delete_memory(rec.id) is True
        assert repo.delete_memory(rec.id) is False
        assert repo.get_by_id(rec.id) is None
    finally:
        db.close()


def test_task_and_reminder_repositories_fk_and_atomic_claim(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "tasks.db")
    db.initialize()
    tasks = TaskRepository(db)
    reminders = ReminderRepository(db)
    try:
        now = datetime.now(UTC)
        past_iso = (now - timedelta(minutes=5)).isoformat()
        future_iso = (now + timedelta(hours=2)).isoformat()

        task = tasks.create_task(
            title="Prepare NEXA demo",
            description="Include memory & task demo",
            priority="high",
            due_at=future_iso,
        )
        assert task.status == "pending"
        assert task.completed_at is None

        updated_task = tasks.update_task(task.id, priority="urgent", status="in_progress")
        assert updated_task is not None
        assert updated_task.priority == "urgent"
        assert updated_task.status == "in_progress"

        # Linked reminders: one past-due, one future
        due_rem = reminders.create_reminder(
            title="Start NEXA demo prep",
            remind_at=past_iso,
            message="Time to test",
            task_id=task.id,
        )
        future_rem = reminders.create_reminder(
            title="Check demo later",
            remind_at=future_iso,
            task_id=task.id,
        )

        # Future reminder cannot be claimed yet
        assert reminders.claim_due_reminder(future_rem.id, now_iso=now.isoformat()) is None

        # Due reminder claims atomically once; repeated calls return None
        due_list = reminders.list_due_reminders(now_iso=now.isoformat())
        assert [r.id for r in due_list] == [due_rem.id]

        claimed_first = reminders.claim_due_reminder(due_rem.id, now_iso=now.isoformat())
        claimed_second = reminders.claim_due_reminder(due_rem.id, now_iso=now.isoformat())
        assert claimed_first is not None
        assert claimed_first.status == "notified"
        assert claimed_first.notified_at is not None
        assert claimed_second is None

        # Snooze & reclaim after snooze time elapses
        snooze_target = (now + timedelta(minutes=10)).isoformat()
        snoozed = reminders.snooze_reminder(due_rem.id, snooze_target)
        assert snoozed is not None
        assert snoozed.status == "snoozed"
        assert snoozed.snooze_count == 1
        assert (
            reminders.claim_due_reminder(
                due_rem.id,
                now_iso=(now + timedelta(minutes=11)).isoformat(),
            )
            is not None
        )

        # Complete and delete task -> ON DELETE SET NULL preserves reminder safely
        completed = tasks.mark_completed(task.id)
        assert completed is not None
        assert completed.status == "completed"
        assert completed.completed_at is not None
        assert len(tasks.list_tasks(status="completed")) == 1

        assert tasks.delete_task(task.id) is True
        orphan = reminders.get_reminder(future_rem.id)
        assert orphan is not None
        assert orphan.task_id is None
    finally:
        db.close()


def test_repositories_resist_sql_injection_and_wildcard_abuse(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "sqli.db")
    db.initialize()
    memories = MemoryRepository(db)
    tasks = TaskRepository(db)
    try:
        memories.create_memory(
            memory_key="fact.pct",
            category="fact",
            content="Discount target is 100% local",
            keywords="local",
        )
        memories.create_memory(
            memory_key="fact.plain",
            category="fact",
            content="User uses Windows 11",
            keywords="windows",
        )
        tasks.create_task(title="Normal task")

        # Parameterized LIKE escapes literal '%' instead of matching every row
        pct_hits = memories.search_memories("100%")
        assert [m.memory_key for m in pct_hits] == ["fact.pct"]

        # Injection payloads never drop tables or leak unrelated rows
        assert memories.search_memories("' OR '1'='1") == []
        assert memories.search_memories("x'); DROP TABLE tasks; --") == []
        assert len(tasks.list_tasks()) == 1
    finally:
        db.close()


def test_validate_safe_memory_content_accepts_safe_and_blocks_secrets(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Safe inputs sanitize control chars and excessive whitespace cleanly
    cleaned = validate_safe_memory_content("  Prefers\x07 concise \n\t  Python   type hints.  ")
    assert cleaned == "Prefers concise Python type hints."

    with pytest.raises(ValidationError):
        validate_safe_memory_content("   \x00   ")
    with pytest.raises(ValidationError):
        validate_safe_memory_content("A" * 301)

    unsafe_samples = [
        "My Wi-Fi password is SuperSecret99",
        "My ATM pin is 4829",
        "Verification OTP is 739104",
        "2FA code: 882190",
        "Card 4111 1111 1111 1111",
        "CVV is 842",
        "OpenAI key sk-proj-abcdefghijklmnop123456",
        "GitHub token ghp_1234567890abcdefghij123456",
        "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjMifQ.signaturepart1234",
        "-----BEGIN RSA PRIVATE KEY----- MIIEowIBAAKCAQEA...",
        "client_secret = my_super_secret_val",
    ]
    with caplog.at_level(logging.WARNING, logger="nexa.security.validators"):
        for secret in unsafe_samples:
            with pytest.raises(PermissionDeniedError):
                validate_safe_memory_content(secret)
            # Sensitive text must never appear in logged warnings
            assert secret not in caplog.text
            assert "SuperSecret99" not in caplog.text
            assert "4111" not in caplog.text
            assert "ghp_" not in caplog.text
