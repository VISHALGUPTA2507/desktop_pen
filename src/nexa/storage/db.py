"""SQLite connection management and versioned schema migrations."""

from __future__ import annotations

import logging
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from nexa.core.exceptions import StorageError

logger = logging.getLogger(__name__)

_MIGRATION_V1 = """
CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    model_name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('system', 'user', 'assistant')),
    content TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_conversations_updated
    ON conversations(updated_at DESC, id DESC);

CREATE INDEX IF NOT EXISTS idx_messages_conv_created
    ON messages(conversation_id, id ASC);
"""

_MIGRATION_V2 = """
CREATE TABLE IF NOT EXISTS action_audit_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    action_id TEXT NOT NULL UNIQUE,
    action_name TEXT NOT NULL,
    target TEXT NOT NULL,
    permission_tier TEXT NOT NULL,
    approval_status TEXT NOT NULL,
    execution_status TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    error_details TEXT
);

CREATE INDEX IF NOT EXISTS idx_audit_timestamp
    ON action_audit_logs(timestamp DESC, id DESC);
"""

_MIGRATION_V3 = """
CREATE TABLE IF NOT EXISTS user_memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_key TEXT NOT NULL UNIQUE,
    category TEXT NOT NULL CHECK (
        category IN ('preference', 'fact', 'project', 'habit', 'instruction')
    ),
    content TEXT NOT NULL CHECK (length(trim(content)) > 0),
    keywords TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT 'explicit' CHECK (source IN ('explicit', 'voice', 'ui')),
    confidence REAL NOT NULL DEFAULT 1.0 CHECK (confidence >= 0.0 AND confidence <= 1.0),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    last_used_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_memories_category
    ON user_memories(category, updated_at DESC, id DESC);

CREATE INDEX IF NOT EXISTS idx_memories_updated
    ON user_memories(updated_at DESC, id DESC);

CREATE TABLE IF NOT EXISTS tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL CHECK (length(trim(title)) > 0),
    description TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'pending' CHECK (
        status IN ('pending', 'in_progress', 'completed', 'cancelled')
    ),
    priority TEXT NOT NULL DEFAULT 'medium' CHECK (
        priority IN ('low', 'medium', 'high', 'urgent')
    ),
    due_at TEXT,
    completed_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_tasks_status_due
    ON tasks(status, due_at ASC, id DESC);

CREATE TABLE IF NOT EXISTS reminders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id INTEGER,
    title TEXT NOT NULL CHECK (length(trim(title)) > 0),
    message TEXT NOT NULL DEFAULT '',
    remind_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'scheduled' CHECK (
        status IN ('scheduled', 'notified', 'snoozed', 'dismissed', 'completed')
    ),
    snooze_count INTEGER NOT NULL DEFAULT 0 CHECK (snooze_count >= 0),
    notified_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (task_id) REFERENCES tasks(id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_reminders_due
    ON reminders(status, remind_at ASC, id ASC);

CREATE INDEX IF NOT EXISTS idx_reminders_task
    ON reminders(task_id);
"""

_MIGRATIONS: tuple[tuple[int, str], ...] = (
    (1, _MIGRATION_V1),
    (2, _MIGRATION_V2),
    (3, _MIGRATION_V3),
)


class DatabaseManager:
    """Thread-safe local SQLite database manager with WAL mode and migrations."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None

    @property
    def db_path(self) -> Path:
        """Return the configured SQLite database file path."""
        return self._db_path

    def initialize(self) -> None:
        """Open the SQLite database, configure pragmas, and apply pending migrations."""
        with self._lock:
            if self._conn is not None:
                return
            try:
                self._db_path.parent.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(
                    self._db_path,
                    check_same_thread=False,
                    timeout=5.0,
                )
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA foreign_keys = ON;")
                conn.execute("PRAGMA journal_mode = WAL;")
                conn.execute("PRAGMA synchronous = NORMAL;")
                conn.execute("PRAGMA busy_timeout = 5000;")
                self._apply_migrations(conn)
                self._conn = conn
                logger.info("SQLite database initialized at %s", self._db_path)
            except sqlite3.Error as exc:
                raise StorageError(f"Failed to initialize SQLite database: {exc}") from exc

    def _apply_migrations(self, conn: sqlite3.Connection) -> None:
        current_version = int(conn.execute("PRAGMA user_version;").fetchone()[0])
        for version, sql in _MIGRATIONS:
            if version <= current_version:
                continue
            with conn:
                conn.executescript(sql)
                conn.execute(f"PRAGMA user_version = {version};")
            logger.info("Applied SQLite schema migration v%s", version)

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Yield the initialized SQLite connection under a reentrant thread lock."""
        with self._lock:
            if self._conn is None:
                self.initialize()
            assert self._conn is not None
            yield self._conn

    def close(self) -> None:
        """Close the SQLite connection cleanly."""
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None
                logger.info("SQLite database closed.")
