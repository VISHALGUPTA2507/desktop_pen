"""Stage 3 automation execution coordinator with PermissionGate, timeouts, and audit logs."""

from __future__ import annotations

import ast
import logging
import operator
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from typing import TYPE_CHECKING

from nexa.ai.manager import ProviderManager
from nexa.automation.app_control import WindowsAppController
from nexa.automation.browser_service import SafeBrowserService
from nexa.automation.file_service import SafeFileService, format_conversation_export
from nexa.automation.input_control import WindowsInputController, default_send_virtual_key
from nexa.automation.models import (
    ActionRequest,
    ActionResult,
    ActionTier,
    ApprovalStatus,
    ExecutionStatus,
)
from nexa.automation.note_composer import NotepadNoteComposer, parse_note_items
from nexa.automation.phase5_dispatch import Phase5ActionDispatcher
from nexa.automation.policy import ACTION_TIERS
from nexa.automation.registry import ToolRegistry, default_tool_registry
from nexa.automation.system_service import WindowsSystemService
from nexa.core.config import AIConfig, AutomationConfig
from nexa.core.exceptions import (
    ActionTimeoutError,
    ActionValidationError,
    AutomationError,
    NexaError,
    PermissionDeniedError,
    ValidationError,
)
from nexa.security.owner_auth import OwnerAuthManager, is_protected_path, is_protected_query
from nexa.security.permissions import PermissionGate
from nexa.security.validators import sanitize_audit_text, validate_approved_input_app
from nexa.storage.repositories import AuditLogRepository, ConversationRepository

if TYPE_CHECKING:
    from nexa.memory.service import MemoryService
    from nexa.reminders.service import ReminderService
    from nexa.tasks.service import TaskService

logger = logging.getLogger(__name__)


class _CombinedCancelEvent(threading.Event):
    """Cancellation event triggered when either caller cancellation or timeout fires."""

    def __init__(self, primary: threading.Event | None, secondary: threading.Event) -> None:
        super().__init__()
        self._primary = primary
        self._secondary = secondary

    def is_set(self) -> bool:
        return bool(
            super().is_set()
            or self._secondary.is_set()
            or (self._primary is not None and self._primary.is_set())
        )

    def wait(self, timeout: float | None = None) -> bool:
        if self.is_set():
            return True
        if self._primary is None:
            return self._secondary.wait(timeout=timeout)
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        while True:
            if self.is_set():
                return True
            step = 0.02
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return self.is_set()
                step = min(step, remaining)
            self._secondary.wait(timeout=step)
            if self.is_set():
                return True


STAGE3_SUPPORTED_ACTIONS: frozenset[str] = frozenset(
    {
        "open_app",
        "discover_apps",
        "list_running_apps",
        "switch_app",
        "close_app",
        "get_system_stats",
        "get_battery_status",
        "get_disk_space",
        "get_wifi_status",
        "get_internet_status",
        "get_os_info",
        "set_volume",
        "take_screenshot",
        "lock_computer",
    }
)


def safe_eval_arithmetic(expression: str) -> tuple[str, float]:
    """Validate and evaluate a strict arithmetic expression (+, -, *, /) via AST."""
    if not isinstance(expression, str):
        raise ActionValidationError("Arithmetic expression must be text.")
    clean = " ".join(expression.strip().split())
    if not clean or len(clean) > 80:
        raise ActionValidationError("Arithmetic expression must be between 1 and 80 characters.")
    allowed_chars = set("0123456789.+-*/() ")
    if any(ch not in allowed_chars for ch in clean):
        raise ActionValidationError(
            "Calculator supports numbers and +, -, *, /, ( ) operators only."
        )
    try:
        node = ast.parse(clean, mode="eval").body
    except SyntaxError as exc:
        raise ActionValidationError("Invalid arithmetic expression syntax.") from exc

    bin_ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
    }
    un_ops = {ast.UAdd: operator.pos, ast.USub: operator.neg}

    def _eval(cur: ast.AST, depth: int) -> float:
        if depth > 12:
            raise ActionValidationError("Arithmetic expression is too deeply nested.")
        if (
            isinstance(cur, ast.Constant)
            and isinstance(cur.value, (int, float))
            and not isinstance(cur.value, bool)
        ):
            return float(cur.value)
        if isinstance(cur, ast.UnaryOp) and type(cur.op) in un_ops:
            return float(un_ops[type(cur.op)](_eval(cur.operand, depth + 1)))
        if isinstance(cur, ast.BinOp) and type(cur.op) in bin_ops:
            left = _eval(cur.left, depth + 1)
            right = _eval(cur.right, depth + 1)
            if isinstance(cur.op, ast.Div) and right == 0:
                raise ActionValidationError("Division by zero is undefined.")
            return float(bin_ops[type(cur.op)](left, right))
        raise ActionValidationError("Unsupported operator or symbol in arithmetic expression.")

    value = _eval(node, 0)
    compact = clean.replace(" ", "")
    return compact, value


STAGE4_FILE_ACTIONS: frozenset[str] = frozenset(
    {
        "list_directory",
        "search_files",
        "get_file_info",
        "read_document",
        "summarize_document",
        "create_folder",
        "copy_file",
        "move_file",
        "rename_file",
        "export_chat",
    }
)

STAGE5_BROWSER_ACTIONS: frozenset[str] = frozenset(
    {
        "open_website",
        "web_search",
        "read_webpage",
        "summarize_webpage",
        "download_file",
    }
)

STAGE5_PHASE5_ACTIONS: frozenset[str] = frozenset(
    {
        "remember_memory",
        "update_memory",
        "search_memories",
        "list_memories",
        "forget_memory",
        "create_task",
        "get_task",
        "list_tasks",
        "search_tasks",
        "update_task",
        "complete_task",
        "cancel_task",
        "delete_task",
        "create_reminder",
        "get_reminder",
        "list_reminders",
        "snooze_reminder",
        "complete_reminder",
        "dismiss_reminder",
        "cancel_reminder",
        "delete_reminder",
    }
)

STAGE6_KEYBOARD_ACTIONS: frozenset[str] = frozenset(
    {
        "type_text",
        "press_key",
        "send_hotkey",
        "write_notepad_note",
        "read_notepad",
        "append_notepad",
        "clear_notepad",
        "calculate_in_calculator",
    }
)

STAGE6_MOUSE_ACTIONS: frozenset[str] = frozenset({"click_mouse"})

STAGE6_INPUT_ACTIONS: frozenset[str] = STAGE6_KEYBOARD_ACTIONS | STAGE6_MOUSE_ACTIONS

SUPPORTED_STAGE_ACTIONS: frozenset[str] = (
    STAGE3_SUPPORTED_ACTIONS
    | STAGE4_FILE_ACTIONS
    | STAGE5_BROWSER_ACTIONS
    | STAGE5_PHASE5_ACTIONS
    | STAGE6_INPUT_ACTIONS
)


class AutomationCoordinator:
    """Executes validated Stage 3–5A/5B actions under PermissionGate, timeouts, and audit logs."""

    def __init__(
        self,
        automation_config: AutomationConfig,
        permission_gate: PermissionGate,
        audit_repository: AuditLogRepository,
        app_controller: WindowsAppController | None = None,
        system_service: WindowsSystemService | None = None,
        file_service: SafeFileService | None = None,
        browser_service: SafeBrowserService | None = None,
        input_controller: WindowsInputController | None = None,
        provider_manager: ProviderManager | None = None,
        ai_config: AIConfig | None = None,
        registry: ToolRegistry | None = None,
        memory_service: MemoryService | None = None,
        task_service: TaskService | None = None,
        reminder_service: ReminderService | None = None,
        conversation_repository: ConversationRepository | None = None,
        owner_auth: OwnerAuthManager | None = None,
    ) -> None:
        self._config = automation_config
        self._ai_config = ai_config
        self._gate = permission_gate
        self._audit = audit_repository
        self._conversations = conversation_repository
        self._owner_auth = owner_auth
        self._apps = app_controller or WindowsAppController(automation_config.allowed_apps)
        self._system = system_service or WindowsSystemService(automation_config.screenshots_dir)
        self._files = file_service or SafeFileService(
            automation_config.approved_roots,
            max_search_results=automation_config.max_search_results,
            max_document_chars=automation_config.max_document_chars,
            provider_manager=provider_manager,
            ai_config=ai_config,
        )
        self._browser = browser_service or SafeBrowserService(
            automation_config.approved_roots,
            provider_manager=provider_manager,
            ai_config=ai_config,
            max_extracted_chars=min(5000, automation_config.max_document_chars),
        )
        self._input = input_controller or WindowsInputController(
            automation_config.allowed_apps,
            allowed_input_apps=automation_config.allowed_input_apps,
            max_input_chars=automation_config.max_input_chars,
        )
        self._completed_input_ids: deque[str] = deque(maxlen=256)
        self._completed_input_lock = threading.Lock()
        self._registry = registry or default_tool_registry(automation_config.action_timeout_seconds)
        self._note_composer = NotepadNoteComposer(
            self._system,
            provider_manager=provider_manager,
            ai_config=ai_config,
            browser_service=self._browser,
        )
        self._phase5 = Phase5ActionDispatcher(
            memory_service=memory_service,
            task_service=task_service,
            reminder_service=reminder_service,
        )

    @property
    def system_service(self) -> WindowsSystemService:
        """Return the underlying WindowsSystemService."""
        return self._system

    @property
    def file_service(self) -> SafeFileService:
        """Return the underlying SafeFileService."""
        return self._files

    @property
    def browser_service(self) -> SafeBrowserService:
        """Return the underlying SafeBrowserService."""
        return self._browser

    @property
    def input_controller(self) -> WindowsInputController:
        """Return the configured WindowsInputController."""
        return self._input

    @property
    def audit_repository(self) -> AuditLogRepository:
        """Return the configured AuditLogRepository."""
        return self._audit

    @property
    def owner_auth(self) -> OwnerAuthManager | None:
        """Return the configured OwnerAuthManager, if any."""
        return self._owner_auth

    def record_owner_auth_event(self, *, verified: bool, detail: str) -> None:
        """Log a sanitized owner authorization decision without recording any passcode."""
        req = ActionRequest(
            action_name="owner_authorize",
            target="protected_data",
            params={},
            source="security",
        )
        self._safe_audit_log(
            request=req,
            tier=ActionTier.CONFIRM,
            approval_status=ApprovalStatus.CONFIRMED if verified else ApprovalStatus.DENIED,
            execution_status=ExecutionStatus.SUCCESS if verified else ExecutionStatus.REJECTED,
            error_details=None if verified else detail,
        )

    def set_active_model(self, model_name: str) -> None:
        """Propagate an updated local Ollama model name to browser, file, and note helpers."""
        if self._ai_config is not None:
            from dataclasses import replace

            self._ai_config = replace(self._ai_config, model=model_name)
        self._files.set_active_model(model_name)
        self._browser.set_active_model(model_name)
        self._note_composer.set_active_model(model_name)

    @property
    def memory_service(self) -> MemoryService | None:
        """Return the configured Phase 5 MemoryService."""
        return self._phase5._memory

    @property
    def task_service(self) -> TaskService | None:
        """Return the configured Phase 5 TaskService."""
        return self._phase5._tasks

    @property
    def reminder_service(self) -> ReminderService | None:
        """Return the configured Phase 5 ReminderService."""
        return self._phase5._reminders

    def is_supported_in_current_stage(self, action_name: str) -> bool:
        """Return True if action_name has an enabled Stage 3 or Stage 4 executor."""
        return action_name in SUPPORTED_STAGE_ACTIONS

    def record_user_denied(self, request: ActionRequest) -> ActionResult:
        """Persist an audit record when the user declines a Level 2 confirmation dialog."""
        tier = ACTION_TIERS.get(request.action_name, ActionTier.CONFIRM)
        msg = f"Cancelled: '{request.action_name}' was not approved by the user."
        self._safe_audit_log(
            request=request,
            tier=tier,
            approval_status=ApprovalStatus.DENIED,
            execution_status=ExecutionStatus.REJECTED,
            error_details="User declined confirmation.",
        )
        return ActionResult(
            action_id=request.action_id,
            action_name=request.action_name,
            tier=tier,
            approval_status=ApprovalStatus.DENIED,
            execution_status=ExecutionStatus.REJECTED,
            message=msg,
            error="Confirmation declined.",
        )

    def execute_request(
        self,
        request: ActionRequest,
        *,
        user_confirmed: bool = False,
        cancel_event: threading.Event | None = None,
        timeout_seconds: float | None = None,
    ) -> ActionResult:
        """Validate, authorize, execute with bounded timeout, and audit-log an action."""
        spec = self._registry.get(request.action_name)
        logger.debug(
            "Coordinator execute_request: action_id=%s action_name=%s registry_found=%s enabled=%s",
            request.action_id,
            request.action_name,
            spec is not None,
            bool(spec and spec.enabled),
        )
        tier = (
            spec.tier
            if spec is not None
            else ACTION_TIERS.get(request.action_name, ActionTier.RESTRICTED)
        )

        # 1. Registry + Stage 3 capability check
        if spec is None or not spec.enabled:
            err = f"Automation action '{request.action_name}' is unknown or disabled."
            self._safe_audit_log(
                request=request,
                tier=tier,
                approval_status=ApprovalStatus.BLOCKED,
                execution_status=ExecutionStatus.REJECTED,
                error_details=err,
            )
            return ActionResult(
                action_id=request.action_id,
                action_name=request.action_name,
                tier=tier,
                approval_status=ApprovalStatus.BLOCKED,
                execution_status=ExecutionStatus.REJECTED,
                message=err,
                error=err,
            )

        if request.action_name not in SUPPORTED_STAGE_ACTIONS:
            err = (
                f"Action '{request.action_name}' is scheduled for a later automation stage "
                "and is not executable yet."
            )
            self._safe_audit_log(
                request=request,
                tier=tier,
                approval_status=ApprovalStatus.BLOCKED,
                execution_status=ExecutionStatus.REJECTED,
                error_details=err,
            )
            return ActionResult(
                action_id=request.action_id,
                action_name=request.action_name,
                tier=tier,
                approval_status=ApprovalStatus.BLOCKED,
                execution_status=ExecutionStatus.REJECTED,
                message=err,
                error=err,
            )

        # 2. Argument validation
        try:
            validated_params = self._registry.validate_arguments(
                request.action_name, request.params
            )
        except (ActionValidationError, ValidationError) as exc:
            err = str(exc)
            self._safe_audit_log(
                request=request,
                tier=tier,
                approval_status=ApprovalStatus.BLOCKED,
                execution_status=ExecutionStatus.REJECTED,
                error_details=err,
            )
            return ActionResult(
                action_id=request.action_id,
                action_name=request.action_name,
                tier=tier,
                approval_status=ApprovalStatus.BLOCKED,
                execution_status=ExecutionStatus.REJECTED,
                message=err,
                error=err,
            )

        # 3. PermissionGate enforcement
        try:
            evaluated_tier, approval_status = self._gate.evaluate_automation_action(
                request.action_name,
                user_confirmed=user_confirmed,
                allow_restricted_delete=self._config.allow_recycle_bin_delete,
            )
        except PermissionDeniedError as exc:
            denied_status = (
                ApprovalStatus.DENIED if tier == ActionTier.CONFIRM else ApprovalStatus.BLOCKED
            )
            err = str(exc)
            self._safe_audit_log(
                request=request,
                tier=tier,
                approval_status=denied_status,
                execution_status=ExecutionStatus.REJECTED,
                error_details=err,
            )
            return ActionResult(
                action_id=request.action_id,
                action_name=request.action_name,
                tier=tier,
                approval_status=denied_status,
                execution_status=ExecutionStatus.REJECTED,
                message=err,
                error=err,
            )

        # 3b. Explicit user consent gate for memory writes (cannot be bypassed by direct calls)
        memory_consent = bool(user_confirmed or request.explicit_user_consent)
        if request.action_name in {"remember_memory", "update_memory"}:
            if not memory_consent:
                err = f"Explicit user consent is required before executing '{request.action_name}'."
                self._safe_audit_log(
                    request=request,
                    tier=ActionTier.CONFIRM,
                    approval_status=ApprovalStatus.DENIED,
                    execution_status=ExecutionStatus.REJECTED,
                    error_details=err,
                )
                return ActionResult(
                    action_id=request.action_id,
                    action_name=request.action_name,
                    tier=ActionTier.CONFIRM,
                    approval_status=ApprovalStatus.DENIED,
                    execution_status=ExecutionStatus.REJECTED,
                    message=err,
                    error=err,
                )
            if user_confirmed:
                evaluated_tier = ActionTier.CONFIRM
                approval_status = ApprovalStatus.CONFIRMED

        # 3c. Owner passcode protection for protected files/credentials/memories
        is_protected_op = self._is_protected_operation(request.action_name, validated_params)
        if is_protected_op and (self._owner_auth is None or not self._owner_auth.is_authorized()):
            configured = bool(self._owner_auth is not None and self._owner_auth.is_configured)
            err = (
                "Owner authorization is required before accessing protected information."
                if configured
                else "Protected information is locked. Set an Owner Passcode in Settings first."
            )
            self._safe_audit_log(
                request=request,
                tier=ActionTier.CONFIRM,
                approval_status=ApprovalStatus.DENIED,
                execution_status=ExecutionStatus.REJECTED,
                error_details="Owner passcode authorization required.",
            )
            return ActionResult(
                action_id=request.action_id,
                action_name=request.action_name,
                tier=ActionTier.CONFIRM,
                approval_status=ApprovalStatus.DENIED,
                execution_status=ExecutionStatus.REJECTED,
                message=err,
                data={
                    "owner_auth_required": True,
                    "auth_configured": configured,
                    "contains_protected_data": True,
                },
                error=err,
            )
        if is_protected_op and self._owner_auth is not None:
            self._owner_auth.touch_session()

        # 4. Pre-execution cancellation & duplicate Stage 6 input guard
        if cancel_event is not None and cancel_event.is_set():
            msg = f"Cancelled '{request.action_name}' before execution."
            self._safe_audit_log(
                request=request,
                tier=evaluated_tier,
                approval_status=approval_status,
                execution_status=ExecutionStatus.CANCELLED,
                error_details="Cancelled before execution.",
            )
            return ActionResult(
                action_id=request.action_id,
                action_name=request.action_name,
                tier=evaluated_tier,
                approval_status=approval_status,
                execution_status=ExecutionStatus.CANCELLED,
                message=msg,
                error="Cancelled",
            )

        if request.action_name in STAGE6_INPUT_ACTIONS:
            with self._completed_input_lock:
                if request.action_id in self._completed_input_ids:
                    err = (
                        f"Action '{request.action_name}' (id={request.action_id}) "
                        "already executed; duplicate input prevented."
                    )
                    return ActionResult(
                        action_id=request.action_id,
                        action_name=request.action_name,
                        tier=evaluated_tier,
                        approval_status=approval_status,
                        execution_status=ExecutionStatus.DUPLICATE,
                        message=err,
                        error=err,
                    )

        effective_timeout = (
            timeout_seconds
            if timeout_seconds is not None
            else (
                max(spec.timeout_seconds, self._config.action_timeout_seconds)
                if spec.name in {"write_notepad_note", "append_notepad"}
                else min(spec.timeout_seconds, self._config.action_timeout_seconds)
            )
        )

        # 5. Execute with timeout & cancellation support
        try:
            data = self._run_with_timeout(
                request.action_name,
                validated_params,
                timeout_seconds=effective_timeout,
                cancel_event=cancel_event,
                explicit_user_consent=memory_consent,
                user_confirmed=user_confirmed,
            )
        except ActionTimeoutError as exc:
            err = str(exc)
            self._safe_audit_log(
                request=request,
                tier=evaluated_tier,
                approval_status=approval_status,
                execution_status=ExecutionStatus.TIMEOUT,
                error_details=err,
            )
            return ActionResult(
                action_id=request.action_id,
                action_name=request.action_name,
                tier=evaluated_tier,
                approval_status=approval_status,
                execution_status=ExecutionStatus.TIMEOUT,
                message=err,
                error=err,
            )
        except InterruptedError:
            msg = f"Action '{request.action_name}' was cancelled."
            self._safe_audit_log(
                request=request,
                tier=evaluated_tier,
                approval_status=approval_status,
                execution_status=ExecutionStatus.CANCELLED,
                error_details="Cancelled during execution.",
            )
            return ActionResult(
                action_id=request.action_id,
                action_name=request.action_name,
                tier=evaluated_tier,
                approval_status=approval_status,
                execution_status=ExecutionStatus.CANCELLED,
                message=msg,
                error="Cancelled",
            )
        except NexaError as exc:
            err = str(exc)
            self._safe_audit_log(
                request=request,
                tier=evaluated_tier,
                approval_status=approval_status,
                execution_status=ExecutionStatus.FAILED,
                error_details=err,
            )
            return ActionResult(
                action_id=request.action_id,
                action_name=request.action_name,
                tier=evaluated_tier,
                approval_status=approval_status,
                execution_status=ExecutionStatus.FAILED,
                message=err,
                error=err,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Unexpected error executing action '%s'", request.action_name)
            err = f"Unexpected automation error: {exc}"
            self._safe_audit_log(
                request=request,
                tier=evaluated_tier,
                approval_status=approval_status,
                execution_status=ExecutionStatus.FAILED,
                error_details=err,
            )
            return ActionResult(
                action_id=request.action_id,
                action_name=request.action_name,
                tier=evaluated_tier,
                approval_status=approval_status,
                execution_status=ExecutionStatus.FAILED,
                message=err,
                error=err,
            )

        summary = str(data.get("message") or f"Completed {request.action_name}.")
        data_status = str(data.get("status") or "")
        if data_status in {"clarify", "not_found"}:
            exec_status = ExecutionStatus.CLARIFY
            audit_err: str | None = "Clarification required; no mutation applied."
        elif data_status == "duplicate":
            exec_status = ExecutionStatus.DUPLICATE
            audit_err = "Duplicate entry skipped; no mutation applied."
        else:
            exec_status = ExecutionStatus.SUCCESS
            audit_err = None

        if request.action_name in STAGE6_INPUT_ACTIONS and exec_status == ExecutionStatus.SUCCESS:
            with self._completed_input_lock:
                self._completed_input_ids.append(request.action_id)

        out_data = dict(data)
        if is_protected_op:
            out_data["contains_protected_data"] = True

        self._safe_audit_log(
            request=request,
            tier=evaluated_tier,
            approval_status=approval_status,
            execution_status=exec_status,
            error_details=audit_err,
        )
        return ActionResult(
            action_id=request.action_id,
            action_name=request.action_name,
            tier=evaluated_tier,
            approval_status=approval_status,
            execution_status=exec_status,
            message=summary,
            data=out_data,
        )

    @staticmethod
    def _is_protected_operation(action_name: str, params: dict[str, object]) -> bool:
        """Return True when an approved operation targets protected files, folders, or secrets."""
        if action_name in {
            "read_document",
            "summarize_document",
            "open_file",
            "get_file_info",
            "copy_file",
            "move_file",
            "rename_file",
            "list_directory",
            "search_files",
            "export_chat",
        }:
            for key in ("path", "source_path", "destination_path", "directory", "query"):
                val = params.get(key)
                if isinstance(val, str) and is_protected_path(val):
                    return True
        if action_name in {"search_memories", "list_memories"}:
            query_val = params.get("query")
            if isinstance(query_val, str) and is_protected_query(query_val):
                return True
        return False

    def _run_with_timeout(
        self,
        action_name: str,
        params: dict[str, object],
        *,
        timeout_seconds: float,
        cancel_event: threading.Event | None,
        explicit_user_consent: bool = False,
        user_confirmed: bool = False,
    ) -> dict[str, object]:
        """Run action handler with bounded wall-clock timeout and cancellation polling."""
        deadline = time.monotonic() + max(0.05, timeout_seconds)
        timeout_cancel = threading.Event()
        effective_cancel: threading.Event = (
            _CombinedCancelEvent(cancel_event, timeout_cancel)
            if cancel_event is not None
            else timeout_cancel
        )
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nexa-auto")
        future = executor.submit(
            self._dispatch_action,
            action_name,
            params,
            effective_cancel,
            explicit_user_consent=explicit_user_consent,
            user_confirmed=user_confirmed,
        )
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Automation action cancelled.")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    timeout_cancel.set()
                    raise ActionTimeoutError(
                        f"Action '{action_name}' timed out after {timeout_seconds:.1f}s."
                    )
                try:
                    return future.result(timeout=min(0.05, remaining))
                except FuturesTimeoutError:
                    continue
        finally:
            timeout_cancel.set()
            executor.shutdown(wait=False, cancel_futures=True)

    def _dispatch_action(
        self,
        action_name: str,
        params: dict[str, object],
        cancel_event: threading.Event | None,
        *,
        explicit_user_consent: bool = False,
        user_confirmed: bool = False,
    ) -> dict[str, object]:
        """Dispatch a verified Stage 3 action to app_control or system_service."""
        if action_name == "open_app":
            folder = str(params["path"]) if "path" in params else None
            return self._apps.open_app(
                str(params["app_name"]),
                folder_path=folder,
                cancel_event=cancel_event,
            )
        if action_name == "discover_apps":
            query = str(params["query"]) if "query" in params else None
            refresh = bool(params.get("refresh", False))
            return self._apps.discover_apps(query=query, refresh=refresh)
        if action_name == "list_running_apps":
            return self._apps.list_running_apps()
        if action_name == "switch_app":
            return self._apps.switch_app(str(params["app_name"]))
        if action_name == "close_app":
            return self._apps.close_app(str(params["app_name"]))
        if action_name == "get_system_stats":
            metric = str(params["metric"]) if "metric" in params else "all"
            return self._system.get_system_stats(metric)
        if action_name == "get_battery_status":
            return self._system.get_battery_status()
        if action_name == "get_disk_space":
            drive = str(params["drive"]) if "drive" in params else None
            return self._system.get_disk_space(drive)
        if action_name == "get_wifi_status":
            return self._system.get_wifi_status()
        if action_name == "get_internet_status":
            return self._system.get_internet_status()
        if action_name == "get_os_info":
            return self._system.get_os_info()
        if action_name == "set_volume":
            return self._system.set_volume(int(params["level"]))  # type: ignore[arg-type]
        if action_name == "take_screenshot":
            filename = str(params["filename"]) if "filename" in params else None
            return self._system.take_screenshot(filename)
        if action_name == "lock_computer":
            return self._system.lock_computer()
        if action_name == "list_directory":
            directory = str(params["directory"]) if "directory" in params else None
            extension = str(params["extension"]) if "extension" in params else None
            return self._files.list_directory(
                directory, extension=extension, cancel_event=cancel_event
            )
        if action_name == "search_files":
            directory = str(params["directory"]) if "directory" in params else None
            extension = str(params["extension"]) if "extension" in params else None
            return self._files.search_files(
                str(params["query"]),
                directory=directory,
                extension=extension,
                cancel_event=cancel_event,
            )
        if action_name == "get_file_info":
            return self._files.get_file_info(str(params["path"]))
        if action_name == "read_document":
            return self._files.read_document(str(params["path"]), cancel_event=cancel_event)
        if action_name == "summarize_document":
            focus = str(params["focus"]) if "focus" in params else None
            return self._files.summarize_document(
                str(params["path"]),
                focus=focus,
                cancel_event=cancel_event,
            )
        if action_name == "create_folder":
            return self._files.create_folder(str(params["path"]))
        if action_name == "copy_file":
            return self._files.copy_file(
                str(params["source_path"]),
                str(params["destination_path"]),
                cancel_event=cancel_event,
            )
        if action_name == "move_file":
            return self._files.move_file(
                str(params["source_path"]),
                str(params["destination_path"]),
                cancel_event=cancel_event,
            )
        if action_name == "rename_file":
            return self._files.rename_file(str(params["path"]), str(params["new_name"]))
        if action_name == "export_chat":
            return self._execute_export_chat(params, cancel_event=cancel_event)
        if action_name == "open_website":
            browser = str(params["preferred_browser"]) if "preferred_browser" in params else None
            return self._browser.open_website(str(params["url"]), preferred_browser=browser)
        if action_name == "web_search":
            import webbrowser

            browser = str(params["preferred_browser"]) if "preferred_browser" in params else None
            site = str(params["site"]) if "site" in params else None
            is_online: bool | None = None
            if (site is not None or browser == "chrome") and (
                self._browser._browser_opener is webbrowser.open_new_tab
            ):
                try:
                    is_online = bool(self._system.get_internet_status().get("online", True))
                except Exception:  # noqa: BLE001
                    is_online = None
            return self._browser.web_search(
                str(params["query"]),
                preferred_browser=browser,
                site=site,
                is_online=is_online,
            )
        if action_name == "read_webpage":
            return self._browser.read_webpage(str(params["url"]), cancel_event=cancel_event)
        if action_name == "summarize_webpage":
            focus = str(params["focus"]) if "focus" in params else None
            return self._browser.summarize_webpage(
                str(params["url"]),
                focus=focus,
                cancel_event=cancel_event,
            )
        if action_name == "download_file":
            filename = str(params["filename"]) if "filename" in params else None
            directory = str(params["directory"]) if "directory" in params else None
            return self._browser.download_file(
                str(params["url"]),
                filename=filename,
                directory=directory,
                cancel_event=cancel_event,
            )
        if action_name in STAGE5_PHASE5_ACTIONS:
            return self._phase5.dispatch(
                action_name,
                params,
                explicit_user_consent=explicit_user_consent,
                user_confirmed=user_confirmed,
            )
        if action_name == "type_text":
            app_name = str(params["app_name"]) if "app_name" in params else None
            save_path = str(params["save_path"]) if "save_path" in params else None
            text_val = str(params["text"])
            if bool(params.get("open_app_first")):
                self._prepare_input_app(app_name, cancel_event=cancel_event)
            typed_res = self._input.type_text(
                text_val,
                app_name=app_name,
                user_confirmed=user_confirmed,
                cancel_event=cancel_event,
            )
            if save_path:
                saved = self._files.write_new_text_file(
                    save_path, text_val + "\n", cancel_event=cancel_event
                )
                typed_res["saved_path"] = saved["path"]
                typed_res["message"] = (
                    f"{typed_res['message']} Also saved safely to {saved['path']}."
                )
            return typed_res
        if action_name == "press_key":
            app_name = str(params["app_name"]) if "app_name" in params else None
            if bool(params.get("open_app_first")):
                self._prepare_input_app(app_name, cancel_event=cancel_event)
            repeat = int(params["repeat"]) if "repeat" in params else 1  # type: ignore[arg-type]
            return self._input.press_key(
                str(params["key"]),
                app_name=app_name,
                repeat=repeat,
                user_confirmed=user_confirmed,
                cancel_event=cancel_event,
            )
        if action_name == "send_hotkey":
            app_name = str(params["app_name"]) if "app_name" in params else None
            if bool(params.get("open_app_first")):
                self._prepare_input_app(app_name, cancel_event=cancel_event)
            return self._input.send_hotkey(
                str(params["keys"]),
                app_name=app_name,
                user_confirmed=user_confirmed,
                cancel_event=cancel_event,
            )
        if action_name == "click_mouse":
            app_name = str(params["app_name"])
            if bool(params.get("open_app_first")):
                self._prepare_input_app(app_name, cancel_event=cancel_event)
            btn = str(params["button"]) if "button" in params else "left"
            return self._input.click_mouse(
                params["x"],
                params["y"],
                app_name=app_name,
                button=btn,
                user_confirmed=user_confirmed,
                cancel_event=cancel_event,
            )
        if action_name == "write_notepad_note":
            app_name = str(params.get("app_name") or self._config.allowed_input_apps[0])
            topic = str(params["topic"]) if "topic" in params else None
            web_research = bool(params.get("web_research", False))
            items = parse_note_items(str(params["items"]))
            max_total = (
                min(4000, max(self._config.max_input_chars, 1600))
                if "topic" in items
                else self._config.max_input_chars
            )
            lines, summary = self._note_composer.compose_lines(
                items,
                topic=topic,
                web_research=web_research,
                max_total_chars=max_total,
                max_line_chars=self._config.max_input_chars,
                cancel_event=cancel_event,
            )
            if bool(params.get("open_app_first", True)):
                self._prepare_input_app(app_name, cancel_event=cancel_event)
            if bool(params.get("new_tab", False)):
                self._input.send_hotkey(
                    "ctrl+n",
                    app_name=app_name,
                    user_confirmed=user_confirmed,
                    cancel_event=cancel_event,
                )
            save_path = str(params["save_path"]) if "save_path" in params else None
            total_chars = self._type_note_lines(
                lines,
                app_name=app_name,
                user_confirmed=user_confirmed,
                cancel_event=cancel_event,
            )
            msg = f"Wrote {len(lines)} line(s) into Notepad:\n{summary}"
            result_data: dict[str, object] = {
                "app_key": app_name,
                "items": list(items),
                "lines_written": len(lines),
                "chars_typed": total_chars,
                "message": msg,
            }
            if save_path:
                saved = self._files.write_new_text_file(
                    save_path, summary + "\n", cancel_event=cancel_event
                )
                result_data["saved_path"] = saved["path"]
                result_data["message"] = f"{msg}\n\nSaved safely to {saved['path']}."
            return result_data
        if action_name == "read_notepad":
            app_name = str(params.get("app_name") or self._config.allowed_input_apps[0])
            if bool(params.get("open_app_first", True)):
                self._prepare_input_app(app_name, cancel_event=cancel_event)
            return self._input.read_text(
                app_name=app_name,
                user_confirmed=user_confirmed,
                cancel_event=cancel_event,
            )
        if action_name == "append_notepad":
            app_name = str(params.get("app_name") or self._config.allowed_input_apps[0])
            if "text" in params and "items" not in params and "topic" not in params:
                lines = [str(params["text"])]
                summary = lines[0]
            else:
                raw_items = str(params.get("items") or "topic")
                items = parse_note_items(raw_items)
                topic = str(params["topic"]) if "topic" in params else None
                web_research = bool(params.get("web_research", False))
                max_total = (
                    min(4000, max(self._config.max_input_chars, 1600))
                    if "topic" in items
                    else self._config.max_input_chars
                )
                lines, summary = self._note_composer.compose_lines(
                    items,
                    topic=topic,
                    web_research=web_research,
                    max_total_chars=max_total,
                    max_line_chars=self._config.max_input_chars,
                    cancel_event=cancel_event,
                )
            if bool(params.get("open_app_first", True)):
                self._prepare_input_app(app_name, cancel_event=cancel_event)
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Desktop append cancelled.")
            # Move cursor to end of existing Notepad text and insert a newline before appending.
            self._input.send_hotkey(
                "ctrl+a",
                app_name=app_name,
                user_confirmed=user_confirmed,
                cancel_event=cancel_event,
            )
            if self._input._send_key is default_send_virtual_key:
                time.sleep(0.05)
            self._input.press_key(
                "right",
                app_name=app_name,
                repeat=1,
                user_confirmed=user_confirmed,
                cancel_event=cancel_event,
            )
            if self._input._send_key is default_send_virtual_key:
                time.sleep(0.05)
            self._input.press_key(
                "enter",
                app_name=app_name,
                repeat=1,
                user_confirmed=user_confirmed,
                cancel_event=cancel_event,
            )
            if self._input._send_key is default_send_virtual_key:
                time.sleep(0.05)
            total_chars = self._type_note_lines(
                lines,
                app_name=app_name,
                user_confirmed=user_confirmed,
                cancel_event=cancel_event,
            )
            return {
                "app_key": app_name,
                "lines_appended": len(lines),
                "chars_typed": total_chars,
                "message": f"Appended {len(lines)} line(s) to Notepad:\n{summary}",
            }
        if action_name == "clear_notepad":
            app_name = str(params.get("app_name") or self._config.allowed_input_apps[0])
            if bool(params.get("open_app_first", True)):
                self._prepare_input_app(app_name, cancel_event=cancel_event)
            return self._input.clear_text(
                app_name=app_name,
                user_confirmed=user_confirmed,
                cancel_event=cancel_event,
            )
        if action_name == "calculate_in_calculator":
            return self._execute_calculate_in_calculator(
                str(params["expression"]),
                user_confirmed=user_confirmed,
                cancel_event=cancel_event,
            )
        raise AutomationError(f"Unsupported automation action '{action_name}'.")

    def _execute_calculate_in_calculator(
        self,
        expression: str,
        *,
        user_confirmed: bool,
        cancel_event: threading.Event | None,
    ) -> dict[str, object]:
        """Evaluate bounded arithmetic safely via AST and drive live Windows Calculator."""
        if not user_confirmed:
            raise PermissionDeniedError(
                "Explicit Level 2 confirmation is required before driving Calculator."
            )
        clean_expr, computed = safe_eval_arithmetic(expression)
        self._apps.open_and_focus("calculator", cancel_event=cancel_event)
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Calculator execution cancelled.")
        info = self._input._inspect_foreground()
        if info.hwnd > 0 and not info.is_elevated and not info.is_password_focused:
            proc_l = info.process_name.lower()
            if proc_l in {"calculatorapp.exe", "calc.exe", "applicationframehost.exe"}:
                self._input._send_key("escape")
                time.sleep(0.05)
                self._input._send_text(clean_expr + "=")
                time.sleep(0.1)
        result_str = (
            str(int(computed))
            if isinstance(computed, float) and computed.is_integer()
            else f"{computed:.6g}"
        )
        return {
            "expression": clean_expr,
            "result": result_str,
            "message": f"Calculated {clean_expr} = {result_str} in Calculator.",
        }

    def _type_note_lines(
        self,
        lines: list[str],
        *,
        app_name: str,
        user_confirmed: bool,
        cancel_event: threading.Event | None,
    ) -> int:
        total_chars = 0
        for idx, line in enumerate(lines):
            res = self._input.type_text(
                line,
                app_name=app_name,
                user_confirmed=user_confirmed,
                cancel_event=cancel_event,
            )
            total_chars += int(res.get("chars_typed", len(line)))  # type: ignore[arg-type]
            if idx + 1 < len(lines):
                self._input.press_key(
                    "enter",
                    app_name=app_name,
                    repeat=1,
                    user_confirmed=user_confirmed,
                    cancel_event=cancel_event,
                )
                if self._input._send_key is default_send_virtual_key:
                    time.sleep(0.05)
        return total_chars

    def _prepare_input_app(
        self,
        app_name: str | None,
        *,
        cancel_event: threading.Event | None = None,
    ) -> None:
        """Open and focus an approved input app only after Level 2 confirmation."""
        target = app_name or self._config.allowed_input_apps[0]
        entry = validate_approved_input_app(
            target,
            self._config.allowed_apps,
            self._config.allowed_input_apps,
        )
        if hasattr(self._apps, "open_and_focus"):
            self._apps.open_and_focus(entry.key, cancel_event=cancel_event)
            return
        self._apps.open_app(entry.key, cancel_event=cancel_event)
        self._apps.switch_app(entry.key)

    def _execute_export_chat(
        self,
        params: dict[str, object],
        *,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, object]:
        if self._conversations is None:
            raise AutomationError("Conversation repository is unavailable for chat export.")
        raw_conv_id = params.get("conversation_id")
        if raw_conv_id is not None:
            conversation = self._conversations.get_conversation(int(raw_conv_id))  # type: ignore[arg-type]
        else:
            recent = self._conversations.list_conversations(limit=1)
            conversation = recent[0] if recent else None
        if conversation is None:
            raise AutomationError("No conversation was found to export.")

        messages = self._conversations.list_messages(conversation.id, limit=500)
        req_fmt = str(params["format"]) if "format" in params else None
        from pathlib import Path as _Path

        inferred_fmt = req_fmt or (
            "md" if _Path(str(params["path"])).suffix.lower() == ".md" else "txt"
        )
        rendered = format_conversation_export(conversation, messages, inferred_fmt)
        return self._files.write_new_text_file(
            str(params["path"]),
            rendered,
            requested_format=req_fmt,
            cancel_event=cancel_event,
        )

    def _safe_audit_log(
        self,
        *,
        request: ActionRequest,
        tier: ActionTier,
        approval_status: ApprovalStatus,
        execution_status: ExecutionStatus,
        error_details: str | None,
    ) -> None:
        """Write an audit entry without crashing UI feedback if DB logging raises."""
        try:
            safe_target = sanitize_audit_text(request.target, max_length=200)
            safe_error = (
                sanitize_audit_text(error_details, max_length=300)
                if error_details is not None
                else None
            )
            self._audit.log_action(
                action_id=request.action_id,
                action_name=request.action_name,
                target=safe_target,
                permission_tier=tier.value,
                approval_status=approval_status.value,
                execution_status=execution_status.value,
                timestamp=request.requested_at,
                error_details=safe_error,
            )
        except Exception:  # noqa: BLE001
            logger.exception("Failed to write audit log for action_id=%s", request.action_id)
