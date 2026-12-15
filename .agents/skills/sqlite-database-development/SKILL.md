---
name: sqlite-database-development
description: >-
  Standards for NEXA's local SQLite persistence layer, including schema design,
  versioned migrations, WAL mode, parameterized queries, and repository
  abstractions. Use when creating or modifying database tables, queries,
  conversation storage, or user memory/settings persistence.
---

# SQLite Database Development

## Description
Governs local SQLite storage (`sqlite3` standard library) for NEXA's conversations, messages, long-term memory notes, and audit/permission logs.

## Responsibilities
- Own `src/nexa/storage/` (connection factory, schema migrations, repository classes).
- Guarantee data integrity, fast local queries, and zero SQL injection risk.
- Keep memory and disk footprint small on Windows.

## Step-by-Step Implementation Instructions
1. **Connection Configuration**:
   - Store the DB in a configurable path (e.g., `%LOCALAPPDATA%\NEXA\nexa.db` or local `data/nexa.db` in dev).
   - Enable `PRAGMA foreign_keys = ON;`, `PRAGMA journal_mode = WAL;`, and `PRAGMA busy_timeout = 5000;` on connection init.
2. **Versioned Migrations**: Maintain sequential SQL migrations (`PRAGMA user_version` or a `schema_migrations` table) so upgrades never drop user data.
3. **Repository Pattern**: Expose clean repository methods (`ConversationRepository`, `MemoryRepository`) returning typed dataclasses—never leak raw `sqlite3.Row` objects to `ui/` or `ai/`.
4. **Bounded Queries**: Always use `LIMIT` / `OFFSET` (or cursor pagination) when fetching message history so RAM stays bounded even after thousands of messages.
5. **Parameterized SQL Only**: Always pass parameters via `?` placeholders. Never use f-strings or `%` formatting to build SQL values.

## Coding Standards
- Always wrap writes in `with conn:` transactions and close connections cleanly on app shutdown.
- Use UTC ISO-8601 timestamps (`datetime.now(timezone.utc).isoformat()`).
- Index foreign keys and frequent sort columns (e.g., `messages(conversation_id, created_at)`).

## Testing Requirements
- Test every migration and repository CRUD operation against `:memory:` or `tmp_path` SQLite databases via `pytest`.
- Verify foreign-key cascade deletes, pagination limits, and migration idempotency.

## Common Errors and Solutions
- **`sqlite3.OperationalError: database is locked`**: Concurrent thread access without WAL/timeout or unclosed connection; enable `WAL` + `busy_timeout`, or serialize writes through a single storage worker/lock.
- **`sqlite3.ProgrammingError: SQLite objects created in a thread can only be used in that same thread`**: Open per-operation connections cleanly or confine DB access to a dedicated storage worker/lock.
