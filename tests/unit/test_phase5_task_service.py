"""Stage 5.3 unit tests for TaskService validation, lifecycle, duplicates, and security."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from nexa.core.exceptions import PermissionDeniedError, ValidationError
from nexa.security.permissions import PermissionGate
from nexa.storage.db import DatabaseManager
from nexa.storage.repositories import MemoryRepository, TaskRepository
from nexa.tasks.service import (
    MAX_TASK_DESCRIPTION_LEN,
    MAX_TASK_QUERY_LEN,
    MAX_TASK_TITLE_LEN,
    TaskService,
)

IST = ZoneInfo("Asia/Kolkata")


def _build_task_env(tmp_path: Path) -> tuple[DatabaseManager, TaskRepository, TaskService]:
    db = DatabaseManager(tmp_path / "tasks_stage53.db")
    db.initialize()
    repo = TaskRepository(db)
    gate = PermissionGate(allow_system_actions=False)
    service = TaskService(repo, permission_gate=gate, timezone_name=IST)
    return db, repo, service


def test_task_crud_lifecycle_and_natural_language_due_dates(tmp_path: Path) -> None:
    db, repo, service = _build_task_env(tmp_path)
    try:
        ref = datetime(2026, 12, 14, 10, 0, 0, tzinfo=IST)

        created = service.create_task(
            "Finish NEXA Phase 5.3",
            description="Implement TaskService and deterministic date parser.",
            priority="high",
            due_at="tomorrow at 10 AM",
            reference_now=ref,
        )
        assert created.status == "created"
        assert created.task is not None
        task = created.task
        assert task.status == "pending"
        assert task.priority == "high"
        # 2026-12-15 10:00+05:30 == 2026-12-15T04:30:00+00:00
        assert task.due_at == "2026-12-15T04:30:00+00:00"

        fetched = service.get_task(task.id)
        assert fetched == task

        # Move to in_progress & urgent priority
        updated = service.update_task(
            task.id,
            status="in_progress",
            priority="urgent",
            description="Updated task notes.",
            due_at="day after tomorrow at 6 PM",
            reference_now=ref,
        )
        assert updated.status == "updated"
        assert updated.task is not None
        assert updated.task.status == "in_progress"
        assert updated.task.priority == "urgent"
        assert updated.task.description == "Updated task notes."

        # Complete task
        completed = service.complete_task(task.id)
        assert completed.status == "completed"
        assert completed.task is not None
        assert completed.task.status == "completed"
        assert completed.task.completed_at is not None

        # Clear due date on an explicit update without touching completed status
        cleared_due = service.update_task(task.id, due_at=None)
        assert cleared_due.status == "updated"
        assert cleared_due.task is not None and cleared_due.task.due_at is None
        assert repo.get_task(task.id) is not None
    finally:
        db.close()


def test_task_duplicate_guard_and_confirmation_for_destructive_ops(tmp_path: Path) -> None:
    db, repo, service = _build_task_env(tmp_path)
    try:
        first = service.create_task("Prepare release checklist", priority="medium")
        assert first.status == "created" and first.task is not None

        # Active duplicate title returns duplicate outcome without silently overwriting or inserting
        dup = service.create_task("  prepare   release checklist ", priority="urgent")
        assert dup.status == "duplicate"
        assert dup.conflicting_tasks == (first.task,)
        assert len(service.list_tasks()) == 1
        assert repo.get_task(first.task.id).priority == "medium"  # type: ignore[union-attr]

        # Explicit allow_duplicate=True permits intentional second task
        allowed_dup = service.create_task("Prepare release checklist", allow_duplicate=True)
        assert allowed_dup.status == "created"
        assert len(service.list_tasks()) == 2

        # Cancelling requires explicit confirmation (PermissionGate)
        need_cancel = service.cancel_task(first.task.id, user_confirmed=False)
        assert need_cancel.status == "confirmation_required"
        assert repo.get_task(first.task.id).status == "pending"  # type: ignore[union-attr]

        # update_task(status="cancelled") also enforces confirmation gate
        need_update_cancel = service.update_task(
            first.task.id, status="cancelled", user_confirmed=False
        )
        assert need_update_cancel.status == "confirmation_required"

        # Confirmed cancellation transitions safely & allows same title creation again
        cancelled = service.cancel_task(first.task.id, user_confirmed=True)
        assert cancelled.status == "cancelled"
        assert cancelled.task is not None and cancelled.task.status == "cancelled"

        # Deleting also requires explicit confirmation
        need_del = service.delete_task(first.task.id, user_confirmed=False)
        assert need_del.status == "confirmation_required"
        assert repo.get_task(first.task.id) is not None

        deleted = service.delete_task(first.task.id, user_confirmed=True)
        assert deleted.status == "deleted"
        assert repo.get_task(first.task.id) is None
    finally:
        db.close()


def test_task_validation_and_missing_targets(tmp_path: Path) -> None:
    db, repo, service = _build_task_env(tmp_path)
    try:
        ref = datetime(2026, 12, 14, 15, 0, 0, tzinfo=IST)

        # Blank or oversized titles/descriptions rejected before DB writes
        for bad_title in ("", "   ", "\x00bad", "x" * (MAX_TASK_TITLE_LEN + 1)):
            with pytest.raises(ValidationError):
                service.create_task(bad_title)

        with pytest.raises(ValidationError):
            service.create_task("Valid title", description="d" * (MAX_TASK_DESCRIPTION_LEN + 1))

        with pytest.raises(ValidationError):
            service.create_task("Valid title", priority="critical")

        with pytest.raises(ValidationError):
            service.create_task("Valid title", status="archived")

        # Naive datetime or past due date rejected
        with pytest.raises(ValidationError):
            service.create_task("Valid title", due_at=datetime(2026, 12, 15, 9, 0))
        with pytest.raises(ValidationError):
            service.create_task("Valid title", due_at="today at 9 AM", reference_now=ref)

        assert repo.list_tasks() == []

        # Missing task IDs handled cleanly
        assert service.get_task(99_999) is None
        assert service.complete_task(99_999).status == "not_found"
        assert service.cancel_task(99_999, user_confirmed=True).status == "not_found"
        assert service.update_task(99_999, title="New").status == "not_found"

        # Invalid task ID types/bounds rejected
        for bad_id in (0, -1, True):
            with pytest.raises(ValidationError):
                service.get_task(bad_id)  # type: ignore[arg-type]

        # Empty update payload rejected
        created = service.create_task("Task A").task
        assert created is not None
        with pytest.raises(ValidationError):
            service.update_task(created.id)
    finally:
        db.close()


def test_task_search_filtering_overdue_and_separation_from_memories(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    db, _, service = _build_task_env(tmp_path)
    mem_repo = MemoryRepository(db)
    try:
        ref = datetime(2026, 12, 14, 12, 0, 0, tzinfo=UTC)
        past_due = ref - timedelta(hours=2)
        future_due = ref + timedelta(days=2)

        with caplog.at_level(logging.INFO):
            t_overdue = service.create_task(
                "Review secret invoice alpha",
                description="Private confidential details inside",
                priority="urgent",
                due_at=past_due,
                allow_past_due=True,
                reference_now=ref,
            ).task
            t_future = service.create_task(
                "Refactor invoice export",
                description="SQLite pagination cleanup",
                priority="low",
                due_at=future_due,
                reference_now=ref,
            ).task
            t_done = service.create_task(
                "Completed invoice task",
                priority="urgent",
                due_at=past_due,
                allow_past_due=True,
                reference_now=ref,
            ).task
            assert t_overdue is not None and t_future is not None and t_done is not None
            service.complete_task(t_done.id)

        # Task descriptions/titles must not leak into info logs
        log_output = "\n".join(rec.getMessage() for rec in caplog.records)
        assert "Private confidential details" not in log_output
        assert "Review secret invoice alpha" not in log_output

        # Priority + overdue filtering
        urgent_tasks = service.list_tasks(priority="urgent")
        assert {t.id for t in urgent_tasks} == {t_overdue.id, t_done.id}

        overdue = service.list_tasks(overdue_only=True, reference_now=ref)
        assert [t.id for t in overdue] == [t_overdue.id]

        # Search by title & description + priority/status filter
        assert len(service.search_tasks("invoice")) == 3
        assert [t.id for t in service.search_tasks("pagination", priority="low")] == [t_future.id]
        assert [t.id for t in service.search_tasks("invoice", status="completed")] == [t_done.id]

        # Task operations stay completely isolated from user_memories
        assert mem_repo.list_memories() == []
    finally:
        db.close()


def test_update_task_preserves_omitted_fields_and_clears_explicit_none(tmp_path: Path) -> None:
    db, _, service = _build_task_env(tmp_path)
    try:
        ref = datetime(2026, 12, 14, 10, 0, 0, tzinfo=IST)
        created = service.create_task(
            "Initial Title",
            description="Initial Description",
            priority="medium",
            due_at="tomorrow at 10 AM",
            reference_now=ref,
        ).task
        assert created is not None
        original_due = created.due_at
        assert original_due == "2026-12-15T04:30:00+00:00"

        # 1. Update ONLY priority without passing due_at -> preserves due_at & other fields
        only_priority = service.update_task(created.id, priority="urgent")
        assert only_priority.status == "updated"
        assert only_priority.task is not None
        assert only_priority.task.priority == "urgent"
        assert only_priority.task.due_at == original_due
        assert only_priority.task.title == "Initial Title"
        assert only_priority.task.description == "Initial Description"
        assert only_priority.task.status == "pending"

        # 2. Update ONLY title without passing due_at -> preserves due_at & other fields
        only_title = service.update_task(created.id, title="Renamed Title")
        assert only_title.status == "updated"
        assert only_title.task is not None
        assert only_title.task.title == "Renamed Title"
        assert only_title.task.due_at == original_due
        assert only_title.task.priority == "urgent"
        assert only_title.task.description == "Initial Description"

        # 3. Update ONLY description without passing due_at -> preserves due_at & other fields
        only_desc = service.update_task(created.id, description="Refined Description")
        assert only_desc.status == "updated"
        assert only_desc.task is not None
        assert only_desc.task.description == "Refined Description"
        assert only_desc.task.due_at == original_due
        assert only_desc.task.title == "Renamed Title"
        assert only_desc.task.priority == "urgent"

        # 4. Explicit due_at=None clears due date while preserving all other fields
        cleared = service.update_task(created.id, due_at=None)
        assert cleared.status == "updated"
        assert cleared.task is not None
        assert cleared.task.due_at is None
        assert cleared.task.title == "Renamed Title"
        assert cleared.task.description == "Refined Description"
        assert cleared.task.priority == "urgent"
        assert cleared.task.status == "pending"
    finally:
        db.close()


def test_task_low_severity_pagination_query_and_cancelled_transition_guards(tmp_path: Path) -> None:
    db, repo, service = _build_task_env(tmp_path)
    try:
        # Reject bool and invalid pagination bounds in list_tasks and search_tasks
        for bad_limit in (True, False, 0, -5):
            with pytest.raises(ValidationError):
                service.list_tasks(limit=bad_limit)  # type: ignore[arg-type]
            with pytest.raises(ValidationError):
                service.search_tasks("demo", limit=bad_limit)  # type: ignore[arg-type]

        for bad_offset in (True, False, -1):
            with pytest.raises(ValidationError):
                service.list_tasks(offset=bad_offset)  # type: ignore[arg-type]

        # Enforce maximum search query length
        with pytest.raises(ValidationError):
            service.search_tasks("q" * (MAX_TASK_QUERY_LEN + 1))

        # Prevent transitioning a cancelled task to completed
        created = service.create_task("Task to cancel").task
        assert created is not None
        cancelled = service.cancel_task(created.id, user_confirmed=True)
        assert cancelled.status == "cancelled"

        with pytest.raises(ValidationError, match="Cancelled tasks cannot be marked completed"):
            service.complete_task(created.id)
        with pytest.raises(ValidationError, match="Cancelled tasks cannot be marked completed"):
            service.update_task(created.id, status="completed")
        stored = repo.get_task(created.id)
        assert stored is not None and stored.status == "cancelled"
    finally:
        db.close()


def test_task_service_rejects_sensitive_secrets_without_blocking_normal_tasks(
    tmp_path: Path,
) -> None:
    db, repo, service = _build_task_env(tmp_path)
    try:
        for secret in (
            "Save my password is MyBankSecret99",
            "ATM PIN is 4829",
            "Use token sk-proj-secret123456789012345678",
        ):
            with pytest.raises(PermissionDeniedError):
                service.create_task(secret)
            with pytest.raises(PermissionDeniedError):
                service.create_task("Normal title", description=secret)

        normal = service.create_task(
            "Finish neural network homework & review notes",
            description="Check chapter 4 equations and prepare summary.",
        )
        assert normal.status == "created"
        assert normal.task is not None
        assert normal.task.title == "Finish neural network homework & review notes"
        with pytest.raises(PermissionDeniedError):
            service.update_task(normal.task.id, title="OTP is 994411")
        assert len(repo.list_tasks()) == 1
    finally:
        db.close()
