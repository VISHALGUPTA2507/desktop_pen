"""Repository abstractions for NEXA conversations and messages."""

from __future__ import annotations

import re
import sqlite3
from datetime import UTC, datetime

from nexa.core.exceptions import StorageError, ValidationError
from nexa.security.validators import sanitize_audit_text
from nexa.storage.db import DatabaseManager
from nexa.storage.models import (
    AuditLogRecord,
    ConversationRecord,
    MemoryRecord,
    MessageRecord,
    ReminderRecord,
    TaskRecord,
)

UNSET = object()
_UNSET = UNSET
MAX_CONVERSATION_TITLE_LEN = 120
_CONVERSATION_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")


def sanitize_conversation_title(title: str) -> str:
    """Validate and sanitize a conversation title up to 120 characters."""
    if not isinstance(title, str) or "\x00" in title:
        raise ValidationError("Conversation title must be valid text.")
    cleaned = " ".join(_CONVERSATION_CTRL_RE.sub(" ", title).split())
    if not cleaned:
        raise ValidationError("Conversation title cannot be empty.")
    if len(cleaned) > MAX_CONVERSATION_TITLE_LEN:
        raise ValidationError(
            f"Conversation title exceeds maximum length of {MAX_CONVERSATION_TITLE_LEN} characters."
        )
    return cleaned


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _escape_like(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class ConversationRepository:
    """Parameterized SQLite CRUD operations for conversations and messages."""

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    def create_conversation(self, title: str, model_name: str) -> ConversationRecord:
        """Create and persist a new conversation."""
        now = _utc_now_iso()
        clean_title = title.strip() or "New Chat"
        try:
            with self._db.connection() as conn:
                with conn:
                    cursor = conn.execute(
                        """
                        INSERT INTO conversations (title, model_name, created_at, updated_at)
                        VALUES (?, ?, ?, ?)
                        """,
                        (clean_title, model_name, now, now),
                    )
                    conv_id = int(cursor.lastrowid)
            return ConversationRecord(
                id=conv_id,
                title=clean_title,
                model_name=model_name,
                created_at=now,
                updated_at=now,
            )
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to create conversation: {exc}") from exc

    def list_conversations(self, limit: int = 50, offset: int = 0) -> list[ConversationRecord]:
        """Return conversations ordered by most recently updated."""
        try:
            with self._db.connection() as conn:
                rows = conn.execute(
                    """
                    SELECT id, title, model_name, created_at, updated_at
                    FROM conversations
                    ORDER BY updated_at DESC, id DESC
                    LIMIT ? OFFSET ?
                    """,
                    (limit, offset),
                ).fetchall()
            return [
                ConversationRecord(
                    id=int(row["id"]),
                    title=str(row["title"]),
                    model_name=str(row["model_name"]),
                    created_at=str(row["created_at"]),
                    updated_at=str(row["updated_at"]),
                )
                for row in rows
            ]
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to list conversations: {exc}") from exc

    def get_conversation(self, conversation_id: int) -> ConversationRecord | None:
        """Return a single conversation by ID, or None if not found."""
        try:
            with self._db.connection() as conn:
                row = conn.execute(
                    """
                    SELECT id, title, model_name, created_at, updated_at
                    FROM conversations
                    WHERE id = ?
                    """,
                    (conversation_id,),
                ).fetchone()
            if row is None:
                return None
            return ConversationRecord(
                id=int(row["id"]),
                title=str(row["title"]),
                model_name=str(row["model_name"]),
                created_at=str(row["created_at"]),
                updated_at=str(row["updated_at"]),
            )
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to load conversation {conversation_id}: {exc}") from exc

    def rename_conversation(self, conversation_id: int, title: str) -> ConversationRecord:
        """Sanitize title (<=120 chars), update conversation, and return updated record."""
        clean_title = sanitize_conversation_title(title)
        now = _utc_now_iso()
        try:
            with self._db.connection() as conn:
                with conn:
                    cursor = conn.execute(
                        """
                        UPDATE conversations
                        SET title = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (clean_title, now, conversation_id),
                    )
                    if cursor.rowcount != 1:
                        raise ValidationError(f"Conversation #{conversation_id} was not found.")
                    row = conn.execute(
                        """
                        SELECT id, title, model_name, created_at, updated_at
                        FROM conversations
                        WHERE id = ?
                        """,
                        (conversation_id,),
                    ).fetchone()
            assert row is not None
            return ConversationRecord(
                id=int(row["id"]),
                title=str(row["title"]),
                model_name=str(row["model_name"]),
                created_at=str(row["created_at"]),
                updated_at=str(row["updated_at"]),
            )
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to rename conversation {conversation_id}: {exc}") from exc

    def search_conversations(
        self,
        query: str,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> list[ConversationRecord]:
        """Search conversations across titles and messages with escaped LIKE wildcards."""
        if not isinstance(query, str) or "\x00" in query:
            raise ValidationError("Conversation search query must be valid text.")
        bounded_limit = max(1, min(200, int(limit)))
        bounded_offset = max(0, int(offset))
        cleaned = " ".join(_CONVERSATION_CTRL_RE.sub(" ", query).split())
        if not cleaned:
            return self.list_conversations(limit=bounded_limit, offset=bounded_offset)
        if len(cleaned) > 160:
            raise ValidationError("Conversation search query exceeds maximum length of 160 chars.")

        pattern = f"%{_escape_like(cleaned)}%"
        try:
            with self._db.connection() as conn:
                rows = conn.execute(
                    """
                    SELECT c.id, c.title, c.model_name, c.created_at, c.updated_at
                    FROM conversations c
                    WHERE c.title LIKE ? ESCAPE '\\'
                       OR EXISTS (
                           SELECT 1
                           FROM messages m
                           WHERE m.conversation_id = c.id
                             AND m.content LIKE ? ESCAPE '\\'
                       )
                    ORDER BY c.updated_at DESC, c.id DESC
                    LIMIT ? OFFSET ?
                    """,
                    (pattern, pattern, bounded_limit, bounded_offset),
                ).fetchall()
            return [
                ConversationRecord(
                    id=int(row["id"]),
                    title=str(row["title"]),
                    model_name=str(row["model_name"]),
                    created_at=str(row["created_at"]),
                    updated_at=str(row["updated_at"]),
                )
                for row in rows
            ]
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to search conversations: {exc}") from exc

    def delete_conversation(self, conversation_id: int) -> None:
        """Delete a conversation and cascade-delete its messages."""
        try:
            with self._db.connection() as conn:
                with conn:
                    conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to delete conversation {conversation_id}: {exc}") from exc

    def add_message(self, conversation_id: int, role: str, content: str) -> MessageRecord:
        """Append a message to a conversation and refresh conversation updated_at."""
        now = _utc_now_iso()
        try:
            with self._db.connection() as conn:
                with conn:
                    cursor = conn.execute(
                        """
                        INSERT INTO messages (conversation_id, role, content, created_at)
                        VALUES (?, ?, ?, ?)
                        """,
                        (conversation_id, role, content, now),
                    )
                    conn.execute(
                        "UPDATE conversations SET updated_at = ? WHERE id = ?",
                        (now, conversation_id),
                    )
                    msg_id = int(cursor.lastrowid)
            return MessageRecord(
                id=msg_id,
                conversation_id=conversation_id,
                role=role,
                content=content,
                created_at=now,
            )
        except sqlite3.Error as exc:
            raise StorageError(
                f"Failed to add message to conversation {conversation_id}: {exc}"
            ) from exc

    def list_messages(
        self,
        conversation_id: int,
        limit: int = 100,
        offset: int = 0,
    ) -> list[MessageRecord]:
        """Return bounded messages in chronological order for a conversation."""
        try:
            with self._db.connection() as conn:
                rows = conn.execute(
                    """
                    SELECT id, conversation_id, role, content, created_at
                    FROM messages
                    WHERE conversation_id = ?
                    ORDER BY id ASC
                    LIMIT ? OFFSET ?
                    """,
                    (conversation_id, limit, offset),
                ).fetchall()
            return [
                MessageRecord(
                    id=int(row["id"]),
                    conversation_id=int(row["conversation_id"]),
                    role=str(row["role"]),
                    content=str(row["content"]),
                    created_at=str(row["created_at"]),
                )
                for row in rows
            ]
        except sqlite3.Error as exc:
            raise StorageError(
                f"Failed to list messages for conversation {conversation_id}: {exc}"
            ) from exc

    def get_recent_messages(self, conversation_id: int, limit: int = 12) -> list[MessageRecord]:
        """Return the latest N messages in chronological order for prompt assembly."""
        try:
            with self._db.connection() as conn:
                rows = conn.execute(
                    """
                    SELECT id, conversation_id, role, content, created_at
                    FROM messages
                    WHERE conversation_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (conversation_id, limit),
                ).fetchall()
            records = [
                MessageRecord(
                    id=int(row["id"]),
                    conversation_id=int(row["conversation_id"]),
                    role=str(row["role"]),
                    content=str(row["content"]),
                    created_at=str(row["created_at"]),
                )
                for row in rows
            ]
            records.reverse()
            return records
        except sqlite3.Error as exc:
            raise StorageError(
                f"Failed to load recent messages for conversation {conversation_id}: {exc}"
            ) from exc


class AuditLogRepository:
    """Parameterized SQLite repository for Phase 4 action audit logs."""

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    def log_action(
        self,
        *,
        action_id: str,
        action_name: str,
        target: str,
        permission_tier: str,
        approval_status: str,
        execution_status: str,
        error_details: str | None = None,
        timestamp: str | None = None,
    ) -> AuditLogRecord:
        """Persist an automation action audit record safely."""
        ts = timestamp or _utc_now_iso()
        safe_target = sanitize_audit_text(target, max_length=200)
        safe_error = (
            sanitize_audit_text(error_details, max_length=300)
            if error_details is not None
            else None
        )
        try:
            with self._db.connection() as conn:
                with conn:
                    cursor = conn.execute(
                        """
                        INSERT INTO action_audit_logs (
                            action_id,
                            action_name,
                            target,
                            permission_tier,
                            approval_status,
                            execution_status,
                            timestamp,
                            error_details
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            action_id,
                            action_name,
                            safe_target,
                            permission_tier,
                            approval_status,
                            execution_status,
                            ts,
                            safe_error,
                        ),
                    )
                    row_id = int(cursor.lastrowid)
            return AuditLogRecord(
                id=row_id,
                action_id=action_id,
                action_name=action_name,
                target=safe_target,
                permission_tier=permission_tier,
                approval_status=approval_status,
                execution_status=execution_status,
                timestamp=ts,
                error_details=safe_error,
            )
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to write audit log '{action_id}': {exc}") from exc

    def list_recent(
        self,
        limit: int = 50,
        offset: int = 0,
        *,
        status_filter: str | None = None,
    ) -> list[AuditLogRecord]:
        """Return bounded audit log entries ordered newest first with optional filter."""
        bounded_limit = max(1, min(200, int(limit)))
        bounded_offset = max(0, int(offset))
        normalized_filter = (status_filter or "all").strip().lower()
        filter_clauses = {
            "all": "",
            "success": "WHERE execution_status = 'success'",
            "denied_blocked": "WHERE approval_status IN ('denied', 'blocked')",
            "failed": "WHERE execution_status IN ('failed', 'timeout')",
        }
        if normalized_filter not in filter_clauses:
            raise ValidationError(f"Unsupported audit status filter '{status_filter}'.")
        where_sql = filter_clauses[normalized_filter]
        sql = f"""
            SELECT
                id,
                action_id,
                action_name,
                target,
                permission_tier,
                approval_status,
                execution_status,
                timestamp,
                error_details
            FROM action_audit_logs
            {where_sql}
            ORDER BY id DESC
            LIMIT ? OFFSET ?
        """
        try:
            with self._db.connection() as conn:
                rows = conn.execute(sql, (bounded_limit, bounded_offset)).fetchall()
            return [self._row_to_audit_record(row) for row in rows]
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to list audit logs: {exc}") from exc

    def get_by_action_id(self, action_id: str) -> AuditLogRecord | None:
        """Fetch a single audit record by its action_id."""
        try:
            with self._db.connection() as conn:
                row = conn.execute(
                    """
                    SELECT
                        id,
                        action_id,
                        action_name,
                        target,
                        permission_tier,
                        approval_status,
                        execution_status,
                        timestamp,
                        error_details
                    FROM action_audit_logs
                    WHERE action_id = ?
                    """,
                    (action_id,),
                ).fetchone()
            if row is None:
                return None
            return self._row_to_audit_record(row)
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to load audit log '{action_id}': {exc}") from exc

    @staticmethod
    def _row_to_audit_record(row: sqlite3.Row) -> AuditLogRecord:
        return AuditLogRecord(
            id=int(row["id"]),
            action_id=str(row["action_id"]),
            action_name=str(row["action_name"]),
            target=str(row["target"]),
            permission_tier=str(row["permission_tier"]),
            approval_status=str(row["approval_status"]),
            execution_status=str(row["execution_status"]),
            timestamp=str(row["timestamp"]),
            error_details=(str(row["error_details"]) if row["error_details"] is not None else None),
        )


class MemoryRepository:
    """Parameterized SQLite CRUD repository for explicit persistent user memories."""

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    def create_memory(
        self,
        *,
        memory_key: str,
        category: str,
        content: str,
        keywords: str = "",
        source: str = "explicit",
        confidence: float = 1.0,
    ) -> MemoryRecord:
        """Insert a new memory row, raising StorageError on duplicate memory_key."""
        clean_key = memory_key.strip().lower()
        clean_content = content.strip()
        if not clean_key or not clean_content:
            raise StorageError("Memory key and content cannot be empty.")

        now = _utc_now_iso()
        try:
            with self._db.connection() as conn:
                with conn:
                    cursor = conn.execute(
                        """
                        INSERT INTO user_memories (
                            memory_key,
                            category,
                            content,
                            keywords,
                            source,
                            confidence,
                            created_at,
                            updated_at,
                            last_used_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL)
                        """,
                        (
                            clean_key,
                            category,
                            clean_content,
                            keywords.strip().lower(),
                            source,
                            float(confidence),
                            now,
                            now,
                        ),
                    )
                    row_id = int(cursor.lastrowid)
            return MemoryRecord(
                id=row_id,
                memory_key=clean_key,
                category=category,
                content=clean_content,
                keywords=keywords.strip().lower(),
                source=source,
                confidence=float(confidence),
                created_at=now,
                updated_at=now,
                last_used_at=None,
            )
        except sqlite3.IntegrityError as exc:
            raise StorageError(
                f"Duplicate memory_key '{clean_key}' violates unique constraint: {exc}"
            ) from exc
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to create memory '{clean_key}': {exc}") from exc

    def get_by_id(self, memory_id: int) -> MemoryRecord | None:
        """Fetch a single memory record by primary key."""
        try:
            with self._db.connection() as conn:
                row = conn.execute(
                    """
                    SELECT
                        id, memory_key, category, content, keywords,
                        source, confidence, created_at, updated_at, last_used_at
                    FROM user_memories
                    WHERE id = ?
                    """,
                    (memory_id,),
                ).fetchone()
            return self._row_to_memory(row) if row is not None else None
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to fetch memory {memory_id}: {exc}") from exc

    def get_by_key(self, memory_key: str) -> MemoryRecord | None:
        """Fetch a single memory record by its canonical memory_key."""
        clean_key = memory_key.strip().lower()
        try:
            with self._db.connection() as conn:
                row = conn.execute(
                    """
                    SELECT
                        id, memory_key, category, content, keywords,
                        source, confidence, created_at, updated_at, last_used_at
                    FROM user_memories
                    WHERE memory_key = ?
                    """,
                    (clean_key,),
                ).fetchone()
            return self._row_to_memory(row) if row is not None else None
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to fetch memory '{clean_key}': {exc}") from exc

    def list_memories(
        self,
        *,
        category: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[MemoryRecord]:
        """List stored memories ordered most recently updated first."""
        bounded_limit = max(1, min(500, int(limit)))
        bounded_offset = max(0, int(offset))
        try:
            with self._db.connection() as conn:
                if category is not None:
                    rows = conn.execute(
                        """
                        SELECT
                            id, memory_key, category, content, keywords,
                            source, confidence, created_at, updated_at, last_used_at
                        FROM user_memories
                        WHERE category = ?
                        ORDER BY updated_at DESC, id DESC
                        LIMIT ? OFFSET ?
                        """,
                        (category, bounded_limit, bounded_offset),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT
                            id, memory_key, category, content, keywords,
                            source, confidence, created_at, updated_at, last_used_at
                        FROM user_memories
                        ORDER BY updated_at DESC, id DESC
                        LIMIT ? OFFSET ?
                        """,
                        (bounded_limit, bounded_offset),
                    ).fetchall()
            return [self._row_to_memory(row) for row in rows]
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to list memories: {exc}") from exc

    def search_memories(
        self,
        query: str,
        *,
        category: str | None = None,
        limit: int = 20,
    ) -> list[MemoryRecord]:
        """Search memories safely using parameterized ESCAPE LIKE matching."""
        clean_query = query.strip()
        if not clean_query:
            return self.list_memories(category=category, limit=limit)
        pattern = f"%{_escape_like(clean_query)}%"
        bounded_limit = max(1, min(200, int(limit)))
        try:
            with self._db.connection() as conn:
                if category is not None:
                    rows = conn.execute(
                        """
                        SELECT
                            id, memory_key, category, content, keywords,
                            source, confidence, created_at, updated_at, last_used_at
                        FROM user_memories
                        WHERE category = ?
                          AND (
                              memory_key LIKE ? ESCAPE '\\'
                              OR content LIKE ? ESCAPE '\\'
                              OR keywords LIKE ? ESCAPE '\\'
                          )
                        ORDER BY updated_at DESC, id DESC
                        LIMIT ?
                        """,
                        (category, pattern, pattern, pattern, bounded_limit),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT
                            id, memory_key, category, content, keywords,
                            source, confidence, created_at, updated_at, last_used_at
                        FROM user_memories
                        WHERE memory_key LIKE ? ESCAPE '\\'
                           OR content LIKE ? ESCAPE '\\'
                           OR keywords LIKE ? ESCAPE '\\'
                        ORDER BY updated_at DESC, id DESC
                        LIMIT ?
                        """,
                        (pattern, pattern, pattern, bounded_limit),
                    ).fetchall()
            return [self._row_to_memory(row) for row in rows]
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to search memories: {exc}") from exc

    def update_memory(
        self,
        memory_id: int,
        *,
        content: str | None = None,
        category: str | None = None,
        keywords: str | None = None,
        confidence: float | None = None,
    ) -> MemoryRecord | None:
        """Update fields of an existing memory row cleanly inside a transaction."""
        existing = self.get_by_id(memory_id)
        if existing is None:
            return None

        new_content = existing.content if content is None else content.strip()
        new_category = existing.category if category is None else category
        new_keywords = existing.keywords if keywords is None else keywords.strip().lower()
        new_conf = existing.confidence if confidence is None else float(confidence)
        now = _utc_now_iso()
        try:
            with self._db.connection() as conn:
                with conn:
                    conn.execute(
                        """
                        UPDATE user_memories
                        SET category = ?, content = ?, keywords = ?, confidence = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (new_category, new_content, new_keywords, new_conf, now, memory_id),
                    )
            return self.get_by_id(memory_id)
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to update memory {memory_id}: {exc}") from exc

    def touch_last_used(self, memory_id: int) -> None:
        """Record latest retrieval timestamp for ranking without altering updated_at."""
        now = _utc_now_iso()
        try:
            with self._db.connection() as conn:
                with conn:
                    conn.execute(
                        "UPDATE user_memories SET last_used_at = ? WHERE id = ?",
                        (now, memory_id),
                    )
        except sqlite3.Error as exc:
            raise StorageError(
                f"Failed to update last_used_at for memory {memory_id}: {exc}"
            ) from exc

    def delete_memory(self, memory_id: int) -> bool:
        """Delete a memory row by ID and return True if a row was removed."""
        try:
            with self._db.connection() as conn:
                with conn:
                    cursor = conn.execute("DELETE FROM user_memories WHERE id = ?", (memory_id,))
                    return cursor.rowcount > 0
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to delete memory {memory_id}: {exc}") from exc

    def delete_by_key(self, memory_key: str) -> bool:
        """Delete a memory row by canonical memory_key."""
        clean_key = memory_key.strip().lower()
        try:
            with self._db.connection() as conn:
                with conn:
                    cursor = conn.execute(
                        "DELETE FROM user_memories WHERE memory_key = ?",
                        (clean_key,),
                    )
                    return cursor.rowcount > 0
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to delete memory '{clean_key}': {exc}") from exc

    @staticmethod
    def _row_to_memory(row: sqlite3.Row) -> MemoryRecord:
        return MemoryRecord(
            id=int(row["id"]),
            memory_key=str(row["memory_key"]),
            category=str(row["category"]),
            content=str(row["content"]),
            keywords=str(row["keywords"]),
            source=str(row["source"]),
            confidence=float(row["confidence"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            last_used_at=(str(row["last_used_at"]) if row["last_used_at"] is not None else None),
        )


class TaskRepository:
    """Parameterized SQLite CRUD repository for personal tasks."""

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    def create_task(
        self,
        *,
        title: str,
        description: str = "",
        priority: str = "medium",
        status: str = "pending",
        due_at: str | None = None,
    ) -> TaskRecord:
        """Create and persist a new task record."""
        clean_title = title.strip()
        if not clean_title:
            raise StorageError("Task title cannot be empty.")
        now = _utc_now_iso()
        completed_at = now if status == "completed" else None
        try:
            with self._db.connection() as conn:
                with conn:
                    cursor = conn.execute(
                        """
                        INSERT INTO tasks (
                            title, description, status, priority,
                            due_at, completed_at, created_at, updated_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            clean_title,
                            description.strip(),
                            status,
                            priority,
                            due_at,
                            completed_at,
                            now,
                            now,
                        ),
                    )
                    task_id = int(cursor.lastrowid)
            return TaskRecord(
                id=task_id,
                title=clean_title,
                description=description.strip(),
                status=status,
                priority=priority,
                due_at=due_at,
                completed_at=completed_at,
                created_at=now,
                updated_at=now,
            )
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to create task: {exc}") from exc

    def get_task(self, task_id: int) -> TaskRecord | None:
        """Fetch a single task record by ID."""
        try:
            with self._db.connection() as conn:
                row = conn.execute(
                    """
                    SELECT
                        id, title, description, status, priority,
                        due_at, completed_at, created_at, updated_at
                    FROM tasks
                    WHERE id = ?
                    """,
                    (task_id,),
                ).fetchone()
            return self._row_to_task(row) if row is not None else None
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to fetch task {task_id}: {exc}") from exc

    def list_tasks(
        self,
        *,
        status: str | None = None,
        due_before: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[TaskRecord]:
        """List tasks with optional status/due filters bounded by LIMIT and OFFSET."""
        bounded_limit = max(1, min(500, int(limit)))
        bounded_offset = max(0, int(offset))
        clauses: list[str] = []
        params: list[object] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if due_before is not None:
            clauses.append("due_at IS NOT NULL AND due_at <= ?")
            params.append(due_before)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT
                id, title, description, status, priority,
                due_at, completed_at, created_at, updated_at
            FROM tasks
            {where_sql}
            ORDER BY CASE WHEN due_at IS NULL THEN 1 ELSE 0 END ASC, due_at ASC, id DESC
            LIMIT ? OFFSET ?
        """
        params.extend([bounded_limit, bounded_offset])
        try:
            with self._db.connection() as conn:
                rows = conn.execute(sql, tuple(params)).fetchall()
            return [self._row_to_task(row) for row in rows]
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to list tasks: {exc}") from exc

    def update_task(
        self,
        task_id: int,
        *,
        title: str | None = None,
        description: str | None = None,
        status: str | None = None,
        priority: str | None = None,
        due_at: object = _UNSET,
    ) -> TaskRecord | None:
        """Update selected fields on an existing task inside a transaction."""
        existing = self.get_task(task_id)
        if existing is None:
            return None

        new_title = existing.title if title is None else title.strip()
        new_desc = existing.description if description is None else description.strip()
        new_status = existing.status if status is None else status
        new_priority = existing.priority if priority is None else priority
        new_due = existing.due_at if due_at is _UNSET else due_at
        now = _utc_now_iso()

        if new_status == "completed" and existing.completed_at is None:
            new_completed_at: str | None = now
        elif new_status != "completed":
            new_completed_at = None
        else:
            new_completed_at = existing.completed_at

        try:
            with self._db.connection() as conn:
                with conn:
                    conn.execute(
                        """
                        UPDATE tasks
                        SET title = ?, description = ?, status = ?, priority = ?,
                            due_at = ?, completed_at = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (
                            new_title,
                            new_desc,
                            new_status,
                            new_priority,
                            new_due,
                            new_completed_at,
                            now,
                            task_id,
                        ),
                    )
            return self.get_task(task_id)
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to update task {task_id}: {exc}") from exc

    def mark_completed(self, task_id: int) -> TaskRecord | None:
        """Mark a task completed with UTC timestamp."""
        return self.update_task(task_id, status="completed")

    def delete_task(self, task_id: int) -> bool:
        """Delete a task row (linked reminders have task_id set to NULL via FK)."""
        try:
            with self._db.connection() as conn:
                with conn:
                    cursor = conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
                    return cursor.rowcount > 0
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to delete task {task_id}: {exc}") from exc

    @staticmethod
    def _row_to_task(row: sqlite3.Row) -> TaskRecord:
        return TaskRecord(
            id=int(row["id"]),
            title=str(row["title"]),
            description=str(row["description"]),
            status=str(row["status"]),
            priority=str(row["priority"]),
            due_at=(str(row["due_at"]) if row["due_at"] is not None else None),
            completed_at=(str(row["completed_at"]) if row["completed_at"] is not None else None),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )


class ReminderRepository:
    """Parameterized SQLite repository with atomic due-reminder claiming."""

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    def create_reminder(
        self,
        *,
        title: str,
        remind_at: str,
        message: str = "",
        task_id: int | None = None,
        status: str = "scheduled",
    ) -> ReminderRecord:
        """Schedule and persist a local reminder optionally linked to a task."""
        clean_title = title.strip()
        if not clean_title:
            raise StorageError("Reminder title cannot be empty.")
        now = _utc_now_iso()
        try:
            with self._db.connection() as conn:
                with conn:
                    cursor = conn.execute(
                        """
                        INSERT INTO reminders (
                            task_id, title, message, remind_at, status,
                            snooze_count, notified_at, created_at, updated_at
                        )
                        VALUES (?, ?, ?, ?, ?, 0, NULL, ?, ?)
                        """,
                        (task_id, clean_title, message.strip(), remind_at, status, now, now),
                    )
                    rem_id = int(cursor.lastrowid)
            return ReminderRecord(
                id=rem_id,
                task_id=task_id,
                title=clean_title,
                message=message.strip(),
                remind_at=remind_at,
                status=status,
                snooze_count=0,
                notified_at=None,
                created_at=now,
                updated_at=now,
            )
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to create reminder: {exc}") from exc

    def get_reminder(self, reminder_id: int) -> ReminderRecord | None:
        """Fetch a single reminder record by ID."""
        try:
            with self._db.connection() as conn:
                row = conn.execute(
                    """
                    SELECT
                        id, task_id, title, message, remind_at, status,
                        snooze_count, notified_at, created_at, updated_at
                    FROM reminders
                    WHERE id = ?
                    """,
                    (reminder_id,),
                ).fetchone()
            return self._row_to_reminder(row) if row is not None else None
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to fetch reminder {reminder_id}: {exc}") from exc

    def list_reminders(
        self,
        *,
        status: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[ReminderRecord]:
        """List reminders ordered chronologically by remind_at."""
        bounded_limit = max(1, min(500, int(limit)))
        bounded_offset = max(0, int(offset))
        try:
            with self._db.connection() as conn:
                if status is not None:
                    rows = conn.execute(
                        """
                        SELECT
                            id, task_id, title, message, remind_at, status,
                            snooze_count, notified_at, created_at, updated_at
                        FROM reminders
                        WHERE status = ?
                        ORDER BY remind_at ASC, id ASC
                        LIMIT ? OFFSET ?
                        """,
                        (status, bounded_limit, bounded_offset),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT
                            id, task_id, title, message, remind_at, status,
                            snooze_count, notified_at, created_at, updated_at
                        FROM reminders
                        ORDER BY remind_at ASC, id ASC
                        LIMIT ? OFFSET ?
                        """,
                        (bounded_limit, bounded_offset),
                    ).fetchall()
            return [self._row_to_reminder(row) for row in rows]
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to list reminders: {exc}") from exc

    def list_due_reminders(
        self,
        *,
        now_iso: str | None = None,
        limit: int = 20,
    ) -> list[ReminderRecord]:
        """Return scheduled or snoozed reminders whose remind_at <= now_iso."""
        cutoff = now_iso or _utc_now_iso()
        bounded_limit = max(1, min(100, int(limit)))
        try:
            with self._db.connection() as conn:
                rows = conn.execute(
                    """
                    SELECT
                        id, task_id, title, message, remind_at, status,
                        snooze_count, notified_at, created_at, updated_at
                    FROM reminders
                    WHERE status IN ('scheduled', 'snoozed') AND remind_at <= ?
                    ORDER BY remind_at ASC, id ASC
                    LIMIT ?
                    """,
                    (cutoff, bounded_limit),
                ).fetchall()
            return [self._row_to_reminder(row) for row in rows]
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to list due reminders: {exc}") from exc

    def claim_due_reminder(
        self,
        reminder_id: int,
        *,
        now_iso: str | None = None,
    ) -> ReminderRecord | None:
        """Atomically transition a due reminder to 'notified' once to block duplicates."""
        now = now_iso or _utc_now_iso()
        try:
            with self._db.connection() as conn:
                with conn:
                    cursor = conn.execute(
                        """
                        UPDATE reminders
                        SET status = 'notified', notified_at = ?, updated_at = ?
                        WHERE id = ? AND status IN ('scheduled', 'snoozed') AND remind_at <= ?
                        """,
                        (now, now, reminder_id, now),
                    )
                    if cursor.rowcount != 1:
                        return None
                    row = conn.execute(
                        """
                        SELECT
                            id, task_id, title, message, remind_at, status,
                            snooze_count, notified_at, created_at, updated_at
                        FROM reminders
                        WHERE id = ?
                        """,
                        (reminder_id,),
                    ).fetchone()
            return self._row_to_reminder(row) if row is not None else None
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to claim reminder {reminder_id}: {exc}") from exc

    def snooze_reminder(self, reminder_id: int, new_remind_at: str) -> ReminderRecord | None:
        """Reschedule a reminder to a future UTC timestamp and increment snooze_count."""
        now = _utc_now_iso()
        try:
            with self._db.connection() as conn:
                with conn:
                    cursor = conn.execute(
                        """
                        UPDATE reminders
                        SET status = 'snoozed',
                            remind_at = ?,
                            snooze_count = snooze_count + 1,
                            updated_at = ?
                        WHERE id = ? AND status IN ('scheduled', 'notified', 'snoozed')
                        """,
                        (new_remind_at, now, reminder_id),
                    )
                    if cursor.rowcount != 1:
                        return None
            return self.get_reminder(reminder_id)
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to snooze reminder {reminder_id}: {exc}") from exc

    def update_status(self, reminder_id: int, status: str) -> ReminderRecord | None:
        """Update reminder lifecycle status (e.g., dismissed, completed, scheduled)."""
        now = _utc_now_iso()
        try:
            with self._db.connection() as conn:
                with conn:
                    cursor = conn.execute(
                        """
                        UPDATE reminders
                        SET status = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (status, now, reminder_id),
                    )
                    if cursor.rowcount != 1:
                        return None
            return self.get_reminder(reminder_id)
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to update reminder {reminder_id} status: {exc}") from exc

    def delete_reminder(self, reminder_id: int) -> bool:
        """Delete a reminder row permanently."""
        try:
            with self._db.connection() as conn:
                with conn:
                    cursor = conn.execute("DELETE FROM reminders WHERE id = ?", (reminder_id,))
                    return cursor.rowcount > 0
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to delete reminder {reminder_id}: {exc}") from exc

    @staticmethod
    def _row_to_reminder(row: sqlite3.Row) -> ReminderRecord:
        return ReminderRecord(
            id=int(row["id"]),
            task_id=(int(row["task_id"]) if row["task_id"] is not None else None),
            title=str(row["title"]),
            message=str(row["message"]),
            remind_at=str(row["remind_at"]),
            status=str(row["status"]),
            snooze_count=int(row["snooze_count"]),
            notified_at=(str(row["notified_at"]) if row["notified_at"] is not None else None),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )
