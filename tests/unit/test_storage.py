"""Unit tests for SQLite database migrations, pragmas, and repositories."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from nexa.storage.db import _MIGRATION_V1, DatabaseManager
from nexa.storage.repositories import AuditLogRepository, ConversationRepository


def test_database_initializes_with_wal_and_foreign_keys(db_manager: DatabaseManager) -> None:
    with db_manager.connection() as conn:
        fk = int(conn.execute("PRAGMA foreign_keys;").fetchone()[0])
        mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
        version = int(conn.execute("PRAGMA user_version;").fetchone()[0])

    assert fk == 1
    assert mode == "wal"
    assert version == 3


def test_migrations_are_idempotent(tmp_path: Path) -> None:
    db_path = tmp_path / "idempotent.db"
    first = DatabaseManager(db_path)
    first.initialize()
    first.close()

    second = DatabaseManager(db_path)
    second.initialize()
    with second.connection() as conn:
        version = int(conn.execute("PRAGMA user_version;").fetchone()[0])
    second.close()
    assert version == 3


def test_v1_to_v2_migration_preserves_existing_chat_history(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_v1.db"
    raw = sqlite3.connect(db_path)
    with raw:
        raw.executescript(_MIGRATION_V1)
        raw.execute(
            "INSERT INTO conversations (id, title, model_name, created_at, updated_at) "
            "VALUES (1, 'Legacy Chat', 'qwen2.5:1.5b', "
            "'2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
        )
        raw.execute(
            "INSERT INTO messages (conversation_id, role, content, created_at) "
            "VALUES (1, 'user', 'Keep my history', '2026-01-01T00:00:00Z')"
        )
        raw.execute("PRAGMA user_version = 1;")
    raw.close()

    manager = DatabaseManager(db_path)
    manager.initialize()
    try:
        conv_repo = ConversationRepository(manager)
        audit_repo = AuditLogRepository(manager)

        convs = conv_repo.list_conversations()
        assert len(convs) == 1
        assert convs[0].title == "Legacy Chat"
        msgs = conv_repo.list_messages(1)
        assert [m.content for m in msgs] == ["Keep my history"]

        entry = audit_repo.log_action(
            action_id="act-1",
            action_name="open_app",
            target="notepad",
            permission_tier="level_1_safe",
            approval_status="auto_allowed",
            execution_status="success",
        )
        assert entry.action_id == "act-1"
        assert audit_repo.get_by_action_id("act-1") == entry
        assert len(audit_repo.list_recent()) == 1
    finally:
        manager.close()


def test_conversation_crud_pagination_and_cascade_delete(
    repository: ConversationRepository,
) -> None:
    conv = repository.create_conversation("Python Help", "qwen2.5:1.5b")
    assert conv.title == "Python Help"

    for idx in range(5):
        role = "user" if idx % 2 == 0 else "assistant"
        repository.add_message(conv.id, role, f"msg-{idx}")

    all_msgs = repository.list_messages(conv.id, limit=10)
    assert [m.content for m in all_msgs] == ["msg-0", "msg-1", "msg-2", "msg-3", "msg-4"]

    recent_two = repository.get_recent_messages(conv.id, limit=2)
    assert [m.content for m in recent_two] == ["msg-3", "msg-4"]

    repository.rename_conversation(conv.id, "Renamed Chat")
    loaded = repository.get_conversation(conv.id)
    assert loaded is not None
    assert loaded.title == "Renamed Chat"

    repository.delete_conversation(conv.id)
    assert repository.get_conversation(conv.id) is None
    assert repository.list_messages(conv.id) == []
