"""Phase 5 action dispatcher routing intent actions to Memory, Task, and Reminder services."""

from __future__ import annotations

import re
from datetime import datetime
from typing import TYPE_CHECKING

from nexa.core.exceptions import AutomationError, PermissionDeniedError, ValidationError
from nexa.storage.models import MemoryRecord, ReminderRecord, TaskRecord
from nexa.tasks.datetime_parser import parse_natural_datetime, resolve_timezone

if TYPE_CHECKING:
    from nexa.memory.service import MemoryService
    from nexa.reminders.service import ReminderService
    from nexa.tasks.service import TaskService

_TIME_ONLY_PREFIX_RE = re.compile(r"^at\s+.+$", re.IGNORECASE)
_SLOT_VALUE_SYNONYMS: dict[str, frozenset[str]] = {
    "language": frozenset(
        {"python", "javascript", "typescript", "rust", "java", "go", "c++", "csharp", "ruby"}
    ),
    "programming": frozenset(
        {"python", "javascript", "typescript", "rust", "java", "go", "c++", "csharp", "ruby"}
    ),
    "editor": frozenset({"vscode", "neovim", "vim", "emacs", "pycharm", "sublime", "cursor"}),
    "ide": frozenset({"vscode", "neovim", "vim", "emacs", "pycharm", "sublime", "cursor"}),
    "theme": frozenset({"dark", "light"}),
}


def _format_local_iso(utc_iso: str | None) -> str:
    if not utc_iso:
        return "none"
    try:
        dt = datetime.fromisoformat(utc_iso.replace("Z", "+00:00"))
        return dt.astimezone(resolve_timezone(None)).strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return utc_iso


class Phase5ActionDispatcher:
    """Executes validated Phase 5 intents through existing Memory, Task, and Reminder services."""

    def __init__(
        self,
        *,
        memory_service: MemoryService | None = None,
        task_service: TaskService | None = None,
        reminder_service: ReminderService | None = None,
    ) -> None:
        self._memory = memory_service
        self._tasks = task_service
        self._reminders = reminder_service

    def dispatch(
        self,
        action_name: str,
        params: dict[str, object],
        *,
        explicit_user_consent: bool = False,
        user_confirmed: bool = False,
    ) -> dict[str, object]:
        """Dispatch a Phase 5 memory, task, or reminder action safely."""
        if action_name in {
            "remember_memory",
            "update_memory",
            "search_memories",
            "list_memories",
            "forget_memory",
        }:
            return self._dispatch_memory(
                action_name,
                params,
                explicit_user_consent=explicit_user_consent,
                user_confirmed=user_confirmed,
            )

        if action_name in {
            "create_task",
            "get_task",
            "list_tasks",
            "search_tasks",
            "update_task",
            "complete_task",
            "cancel_task",
            "delete_task",
        }:
            return self._dispatch_task(action_name, params, user_confirmed=user_confirmed)

        if action_name in {
            "create_reminder",
            "get_reminder",
            "list_reminders",
            "snooze_reminder",
            "complete_reminder",
            "dismiss_reminder",
            "cancel_reminder",
            "delete_reminder",
        }:
            return self._dispatch_reminder(action_name, params, user_confirmed=user_confirmed)

        raise AutomationError(f"Unsupported Phase 5 action '{action_name}'.")

    # ------------------------------------------------------------------
    # Memory actions
    # ------------------------------------------------------------------
    def _dispatch_memory(
        self,
        action_name: str,
        params: dict[str, object],
        *,
        explicit_user_consent: bool = False,
        user_confirmed: bool = False,
    ) -> dict[str, object]:
        if self._memory is None:
            raise AutomationError("Personal memory service is unavailable.")

        if action_name == "remember_memory":
            if not explicit_user_consent:
                raise PermissionDeniedError(
                    "Explicit user consent is required to save personal memories."
                )
            outcome = self._memory.remember_memory(
                str(params["content"]),
                category=str(params.get("category") or "fact"),
                memory_key=(str(params["memory_key"]) if "memory_key" in params else None),
                explicit_user_consent=explicit_user_consent,
            )
            return {
                "message": outcome.clarification_question or outcome.message,
                "status": outcome.status,
                "phase5_domain": "memory" if outcome.status in {"saved", "updated"} else "",
            }

        if action_name == "update_memory":
            if not explicit_user_consent:
                raise PermissionDeniedError(
                    "Explicit user consent is required to update personal memories."
                )
            identifier = str(params["identifier"]).strip()
            new_content = str(params["content"]).strip()
            category = str(params["category"]) if "category" in params else None

            matches = self._find_memories_for_identifier(identifier, new_content=new_content)
            if not matches:
                msg = (
                    f"I could not find a saved memory matching '{identifier}'. "
                    f"Say 'Remember that {new_content}' if you'd like me to save it."
                )
                return {"message": msg, "status": "not_found"}
            if len(matches) > 1:
                keys = ", ".join(m.memory_key for m in matches[:4])
                return {
                    "message": (
                        f"Multiple memories matched '{identifier}' ({keys}). "
                        "Which memory key should I update?"
                    ),
                    "status": "clarify",
                }
            updated = self._memory.update_memory(
                memory_id=matches[0].id,
                content=new_content,
                category=category,
                explicit_user_consent=explicit_user_consent,
            )
            if updated is None:
                return {"message": "Memory no longer exists.", "status": "not_found"}
            return {
                "message": f"Updated memory '{updated.memory_key}': {updated.content}",
                "status": "updated",
                "phase5_domain": "memory",
            }

        if action_name == "search_memories":
            query = str(params["query"])
            category = str(params["category"]) if "category" in params else None
            results = self._memory.search_memories(query, category=category, limit=10)
            if not results:
                return {"message": f"No saved memories matched '{query}'.", "count": 0}
            lines = [f"- [{m.category}] {m.memory_key}: {m.content}" for m in results]
            return {
                "message": "Saved memories:\n" + "\n".join(lines),
                "count": len(results),
            }

        if action_name == "list_memories":
            category = str(params["category"]) if "category" in params else None
            results = self._memory.list_memories(category=category, limit=15)
            if not results:
                label = f" in category '{category}'" if category else ""
                return {"message": f"You have no saved memories{label}.", "count": 0}
            lines = [f"- [{m.category}] {m.memory_key}: {m.content}" for m in results]
            return {
                "message": "Saved memories:\n" + "\n".join(lines),
                "count": len(results),
            }

        # forget_memory (already confirmed via Level 2 dialog)
        if not user_confirmed:
            raise PermissionDeniedError(
                "Explicit user confirmation is required to forget saved memories."
            )
        identifier = str(params["identifier"]).strip()
        ident_lower = identifier.lower()
        if any(
            phrase in ident_lower
            for phrase in ("previous preference", "my preference", "last preference")
        ):
            prefs = self._memory.list_memories(category="preference", limit=5)
            if not prefs:
                return {
                    "message": "No saved preference memories were found.",
                    "status": "not_found",
                }
            if len(prefs) > 1:
                keys = ", ".join(m.memory_key for m in prefs[:4])
                return {
                    "message": (
                        f"You have multiple saved preferences ({keys}). "
                        "Please specify which one you want me to forget."
                    ),
                    "status": "clarify",
                }
            identifier = prefs[0].memory_key

        outcome = self._memory.forget_memory(identifier, user_confirmed=user_confirmed)
        return {
            "message": outcome.clarification_question or outcome.message,
            "status": outcome.status,
            "phase5_domain": "memory" if outcome.status == "deleted" else "",
        }

    def _find_memories_for_identifier(
        self, identifier: str, *, new_content: str = ""
    ) -> list[MemoryRecord]:
        assert self._memory is not None
        cleaned = identifier.strip()
        if cleaned.isdigit():
            all_items = self._memory.list_memories(limit=200)
            return [m for m in all_items if m.id == int(cleaned)]

        direct = self._memory.search_memories(cleaned, limit=10)
        if direct:
            return direct

        tokens = [
            tok
            for tok in re.findall(r"[a-z0-9]+", cleaned.lower())
            if tok not in {"my", "the", "saved", "memory", "preferred", "preference"}
        ]
        for tok in tokens:
            hits = self._memory.search_memories(tok, limit=10)
            if hits:
                return hits

        # Bounded slot/value overlap fallback (never returns unrelated preference entries)
        value_tokens = {
            tok
            for tok in re.findall(r"[a-z0-9]+", new_content.lower())
            if tok not in set(tokens) and len(tok) >= 3
        }
        synonym_terms: set[str] = set()
        for tok in tokens:
            synonym_terms.update(_SLOT_VALUE_SYNONYMS.get(tok, ()))
        search_terms = value_tokens | synonym_terms
        if search_terms:
            candidates = self._memory.list_memories(limit=50)
            overlapping = [
                rec
                for rec in candidates
                if search_terms
                & set(re.findall(r"[a-z0-9]+", f"{rec.memory_key} {rec.content}".lower()))
            ]
            if overlapping:
                return overlapping
        return []

    # ------------------------------------------------------------------
    # Task actions
    # ------------------------------------------------------------------
    def _dispatch_task(
        self,
        action_name: str,
        params: dict[str, object],
        *,
        user_confirmed: bool = False,
    ) -> dict[str, object]:
        if self._tasks is None:
            raise AutomationError("Task management service is unavailable.")

        if action_name == "get_task":
            target, err = self._resolve_single_task(str(params["identifier"]), active_only=False)
            if err is not None or target is None:
                return {"message": err or "Task not found.", "status": "clarify"}
            due = _format_local_iso(target.due_at)
            desc = f"\nDescription: {target.description}" if target.description else ""
            return {
                "message": (
                    f"Task #{target.id}: {target.title} "
                    f"(status: {target.status}, priority: {target.priority}, due: {due}){desc}"
                ),
                "status": "found",
            }

        if action_name == "create_task":
            due_expr = str(params["due_at"]) if "due_at" in params else None
            resolved_due, clarify_msg = self._resolve_nl_datetime_or_clarify(due_expr)
            if clarify_msg is not None:
                return {"message": clarify_msg, "status": "clarify"}
            outcome = self._tasks.create_task(
                str(params["title"]),
                description=str(params.get("description") or ""),
                priority=str(params.get("priority") or "medium"),
                due_at=resolved_due,
            )
            if outcome.status == "duplicate" and outcome.task is not None:
                return {
                    "message": (
                        f"You already have an active task titled '{outcome.task.title}' "
                        f"(id={outcome.task.id}). Would you like to update it instead?"
                    ),
                    "status": "duplicate",
                }
            due_note = (
                f" (due {_format_local_iso(outcome.task.due_at)})"
                if outcome.task and outcome.task.due_at
                else ""
            )
            prio = outcome.task.priority if outcome.task else "medium"
            return {
                "message": f"Created {prio}-priority task '{params['title']}'{due_note}.",
                "status": outcome.status,
                "phase5_domain": "tasks" if outcome.status == "created" else "",
            }

        if action_name == "list_tasks":
            status = str(params["status"]) if "status" in params else None
            priority = str(params["priority"]) if "priority" in params else None
            overdue_only = bool(params.get("overdue_only", False))
            tasks = self._tasks.list_tasks(
                status=status,
                priority=priority,
                overdue_only=overdue_only,
                limit=20,
            )
            if not tasks:
                return {"message": "No matching tasks found.", "count": 0}
            lines = [self._format_task_line(t) for t in tasks]
            return {"message": "Tasks:\n" + "\n".join(lines), "count": len(tasks)}

        if action_name == "search_tasks":
            query = str(params["query"])
            status = str(params["status"]) if "status" in params else None
            priority = str(params["priority"]) if "priority" in params else None
            tasks = self._tasks.search_tasks(query, status=status, priority=priority, limit=15)
            if not tasks:
                return {"message": f"No tasks matched '{query}'.", "count": 0}
            lines = [self._format_task_line(t) for t in tasks]
            return {"message": "Matching tasks:\n" + "\n".join(lines), "count": len(tasks)}

        if action_name == "update_task":
            target, err = self._resolve_single_task(str(params["identifier"]), active_only=False)
            if err is not None or target is None:
                return {"message": err or "Task not found.", "status": "clarify"}
            due_expr = str(params["due_at"]) if "due_at" in params else None
            resolved_due = None
            if due_expr is not None:
                resolved_due, clarify_msg = self._resolve_nl_datetime_or_clarify(due_expr)
                if clarify_msg is not None:
                    return {"message": clarify_msg, "status": "clarify"}
            update_kwargs: dict[str, object] = {}
            if "title" in params:
                update_kwargs["title"] = str(params["title"])
            if "description" in params:
                update_kwargs["description"] = str(params["description"])
            if "priority" in params:
                update_kwargs["priority"] = str(params["priority"])
            if resolved_due is not None:
                update_kwargs["due_at"] = resolved_due
            outcome = self._tasks.update_task(target.id, **update_kwargs)  # type: ignore[arg-type]
            return {
                "message": outcome.message,
                "status": outcome.status,
                "phase5_domain": "tasks" if outcome.status == "updated" else "",
            }

        if action_name == "complete_task":
            target, err = self._resolve_single_task(str(params["identifier"]), active_only=True)
            if err is not None or target is None:
                return {"message": err or "No matching active task found.", "status": "clarify"}
            outcome = self._tasks.complete_task(target.id)
            return {
                "message": outcome.message,
                "status": outcome.status,
                "phase5_domain": "tasks" if outcome.status == "completed" else "",
            }

        if action_name == "cancel_task":
            target, err = self._resolve_single_task(str(params["identifier"]), active_only=True)
            if err is not None or target is None:
                return {"message": err or "No matching active task found.", "status": "clarify"}
            outcome = self._tasks.cancel_task(target.id, user_confirmed=user_confirmed)
            return {
                "message": outcome.message,
                "status": outcome.status,
                "phase5_domain": "tasks" if outcome.status == "cancelled" else "",
            }

        # delete_task (already confirmed via Level 2 dialog)
        target, err = self._resolve_single_task(str(params["identifier"]), active_only=False)
        if err is not None or target is None:
            return {"message": err or "Task not found.", "status": "clarify"}
        outcome = self._tasks.delete_task(target.id, user_confirmed=user_confirmed)
        return {
            "message": outcome.message,
            "status": outcome.status,
            "phase5_domain": "tasks" if outcome.status == "deleted" else "",
        }

    def _resolve_single_task(
        self, identifier: str, *, active_only: bool
    ) -> tuple[TaskRecord | None, str | None]:
        assert self._tasks is not None
        cleaned = identifier.strip().lstrip("#").strip()
        if cleaned.isdigit():
            rec = self._tasks.get_task(int(cleaned))
            if rec is None:
                return None, f"Task #{cleaned} was not found."
            return rec, None

        candidates = self._tasks.search_tasks(cleaned, limit=10)
        if not candidates and cleaned.lower() in {
            "cancelled",
            "completed",
            "pending",
            "in_progress",
        }:
            candidates = self._tasks.list_tasks(status=cleaned.lower(), limit=10)
            if active_only:
                candidates = [t for t in candidates if t.status in {"pending", "in_progress"}]
            if not candidates:
                return None, f"No {cleaned.lower()} tasks were found."
            if len(candidates) > 1:
                choices = "; ".join(f"#{t.id} '{t.title}'" for t in candidates[:4])
                return None, (
                    f"Multiple {cleaned.lower()} tasks found: {choices}. "
                    "Please specify the exact task title or ID."
                )
            return candidates[0], None

        if active_only:
            candidates = [t for t in candidates if t.status in {"pending", "in_progress"}]

        if not candidates:
            return None, f"No matching active task was found for '{cleaned}'."
        if len(candidates) > 1:
            choices = "; ".join(f"#{t.id} '{t.title}'" for t in candidates[:4])
            return None, (
                f"Multiple tasks matched '{cleaned}': {choices}. "
                "Please specify the exact task title or ID."
            )
        return candidates[0], None

    @staticmethod
    def _format_task_line(task: TaskRecord) -> str:
        due = f" | due {_format_local_iso(task.due_at)}" if task.due_at else ""
        return f"- #{task.id} [{task.priority}] {task.title} ({task.status}{due})"

    # ------------------------------------------------------------------
    # Reminder actions
    # ------------------------------------------------------------------
    def _dispatch_reminder(
        self,
        action_name: str,
        params: dict[str, object],
        *,
        user_confirmed: bool = False,
    ) -> dict[str, object]:
        if self._reminders is None:
            raise AutomationError("Reminder service is unavailable.")

        if action_name == "get_reminder":
            target, err = self._resolve_single_reminder(
                str(params["identifier"]), active_only=False
            )
            if err is not None or target is None:
                return {"message": err or "Reminder not found.", "status": "clarify"}
            when_str = _format_local_iso(target.remind_at)
            details = f" | note: {target.message}" if target.message else ""
            return {
                "message": (
                    f"Reminder #{target.id}: {target.title} "
                    f"(status: {target.status}, when: {when_str}, snoozed x{target.snooze_count})"
                    f"{details}"
                ),
                "status": "found",
            }

        if action_name == "create_reminder":
            title = str(params["title"]).strip()
            remind_expr = str(params["remind_at"]).strip()
            message = str(params.get("message") or "")
            parsed_dt, clarify_msg = self._resolve_nl_datetime_or_clarify(remind_expr)
            if clarify_msg is not None or parsed_dt is None:
                return {
                    "message": clarify_msg or "Please clarify when I should remind you.",
                    "status": "clarify",
                }

            linked_task_id: int | None = None
            if self._tasks is not None:
                task_matches = [
                    t
                    for t in self._tasks.search_tasks(title, limit=5)
                    if t.status in {"pending", "in_progress"}
                ]
                if len(task_matches) == 1:
                    linked_task_id = task_matches[0].id

            outcome = self._reminders.create_reminder(
                title,
                parsed_dt,
                message=message,
                task_id=linked_task_id,
            )
            if outcome.status == "duplicate":
                return {
                    "message": f"You already have a reminder set for '{title}' at that time.",
                    "status": "duplicate",
                }
            when_str = _format_local_iso(outcome.reminder.remind_at if outcome.reminder else None)
            return {
                "message": f"Scheduled reminder '{title}' for {when_str}.",
                "status": outcome.status,
                "phase5_domain": "reminders" if outcome.status == "created" else "",
            }

        if action_name == "list_reminders":
            status = str(params["status"]) if "status" in params else None
            reminders = self._reminders.list_reminders(status=status, limit=15)
            if not reminders:
                return {"message": "No matching reminders found.", "count": 0}
            lines = [
                f"- #{r.id} {r.title} ({r.status} | {_format_local_iso(r.remind_at)})"
                for r in reminders
            ]
            return {"message": "Reminders:\n" + "\n".join(lines), "count": len(reminders)}

        if action_name == "snooze_reminder":
            identifier = str(params["identifier"]) if "identifier" in params else None
            minutes = int(params["minutes"]) if "minutes" in params else 10  # type: ignore[arg-type]
            target, err = self._resolve_single_reminder(identifier)
            if err is not None or target is None:
                return {
                    "message": err or "No active reminder found to snooze.",
                    "status": "clarify",
                }
            outcome = self._reminders.snooze_reminder(target.id, snooze_minutes=minutes)
            return {
                "message": f"Snoozed '{target.title}' for {minutes} minutes.",
                "status": outcome.status,
                "phase5_domain": "reminders" if outcome.status == "snoozed" else "",
            }

        if action_name == "complete_reminder":
            identifier = str(params["identifier"]) if "identifier" in params else None
            target, err = self._resolve_single_reminder(identifier)
            if err is not None or target is None:
                return {"message": err or "No matching reminder found.", "status": "clarify"}
            outcome = self._reminders.complete_reminder(target.id)
            return {
                "message": outcome.message,
                "status": outcome.status,
                "phase5_domain": "reminders" if outcome.status == "completed" else "",
            }

        if action_name == "dismiss_reminder":
            identifier = str(params["identifier"]) if "identifier" in params else None
            target, err = self._resolve_single_reminder(identifier)
            if err is not None or target is None:
                return {"message": err or "No matching reminder found.", "status": "clarify"}
            outcome = self._reminders.dismiss_reminder(target.id, user_confirmed=user_confirmed)
            return {
                "message": outcome.message,
                "status": outcome.status,
                "phase5_domain": "reminders" if outcome.status == "dismissed" else "",
            }

        if action_name == "cancel_reminder":
            identifier = str(params["identifier"]) if "identifier" in params else None
            target, err = self._resolve_single_reminder(identifier)
            if err is not None or target is None:
                return {"message": err or "No matching reminder found.", "status": "clarify"}
            outcome = self._reminders.cancel_reminder(target.id, user_confirmed=user_confirmed)
            return {
                "message": outcome.message,
                "status": outcome.status,
                "phase5_domain": "reminders" if outcome.status == "dismissed" else "",
            }

        # delete_reminder (already confirmed via Level 2 dialog)
        identifier = str(params["identifier"])
        target, err = self._resolve_single_reminder(identifier, active_only=False)
        if err is not None or target is None:
            return {"message": err or "Reminder not found.", "status": "clarify"}
        outcome = self._reminders.delete_reminder(target.id, user_confirmed=user_confirmed)
        return {
            "message": outcome.message,
            "status": outcome.status,
            "phase5_domain": "reminders" if outcome.status == "deleted" else "",
        }

    def _resolve_single_reminder(
        self,
        identifier: str | None,
        *,
        active_only: bool = True,
    ) -> tuple[ReminderRecord | None, str | None]:
        assert self._reminders is not None
        cleaned = (identifier or "").strip().lstrip("#").strip()
        if cleaned.isdigit():
            rec = self._reminders.get_reminder(int(cleaned))
            if rec is None:
                return None, f"Reminder #{cleaned} was not found."
            return rec, None

        all_reminders = self._reminders.list_reminders(limit=50)
        pool = (
            [r for r in all_reminders if r.status in {"notified", "scheduled", "snoozed"}]
            if active_only
            else all_reminders
        )
        if not cleaned or cleaned.lower() in {"this", "current", "latest"}:
            notified = [r for r in pool if r.status == "notified"]
            if len(notified) == 1:
                return notified[0], None
            if len(pool) == 1:
                return pool[0], None
            if not pool:
                return None, "You have no active or recently triggered reminders."
            choices = "; ".join(f"#{r.id} '{r.title}'" for r in pool[:4])
            return None, f"Multiple reminders found ({choices}). Please specify which one."

        matches = [r for r in pool if cleaned.lower() in r.title.lower()]
        if not matches:
            scope = "active " if active_only else ""
            return None, f"No {scope}reminder matched '{cleaned}'."
        if len(matches) > 1:
            choices = "; ".join(f"#{r.id} '{r.title}'" for r in matches[:4])
            return None, f"Multiple reminders matched '{cleaned}': {choices}."
        return matches[0], None

    @staticmethod
    def _resolve_nl_datetime_or_clarify(
        expr: str | None,
    ) -> tuple[datetime | None, str | None]:
        if expr is None:
            return None, None
        candidate = f"today {expr}" if _TIME_ONLY_PREFIX_RE.match(expr.strip()) else expr.strip()
        try:
            return parse_natural_datetime(candidate), None
        except ValidationError as exc:
            if _TIME_ONLY_PREFIX_RE.match(expr.strip()) and "past" in str(exc).lower():
                return None, (
                    f"'{expr.strip()}' has already passed today. "
                    f"Did you mean 'tomorrow {expr.strip()}'?"
                )
            return None, (
                f"I could not determine an exact date/time from '{expr}' ({exc}). "
                "Please specify a clear date and time such as 'tomorrow at 6 PM'."
            )
