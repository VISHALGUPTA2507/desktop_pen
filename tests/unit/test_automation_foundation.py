"""Stage 1 unit tests for Phase 4 automation foundation, 3-level security, and audit logs."""

from __future__ import annotations

from pathlib import Path

import pytest

from nexa.automation.models import (
    ActionRequest,
    ActionResult,
    ActionTier,
    ApprovalStatus,
    ExecutionStatus,
)
from nexa.core.config import AppConfig, default_allowed_apps
from nexa.core.exceptions import (
    ActionTimeoutError,
    ActionValidationError,
    AutomationError,
    NexaError,
    PermissionDeniedError,
    ValidationError,
)
from nexa.security.permissions import PermissionGate
from nexa.security.validators import (
    reject_shell_command,
    validate_allowed_app,
    validate_approved_filesystem_path,
    validate_external_https_url,
)
from nexa.storage.db import DatabaseManager
from nexa.storage.repositories import AuditLogRepository


def test_automation_models_config_and_exceptions(tmp_path: Path) -> None:
    assert issubclass(AutomationError, NexaError)
    assert issubclass(ActionValidationError, AutomationError)
    assert issubclass(ActionTimeoutError, AutomationError)

    cfg = AppConfig(data_dir=tmp_path)
    assert cfg.automation.allow_shell_execution is False
    assert cfg.automation.allow_recycle_bin_delete is False
    assert "chrome" in cfg.automation.allowed_apps
    assert cfg.automation.screenshots_dir == (tmp_path / "screenshots").resolve()

    req = ActionRequest(action_name="open_app", target="chrome", source="voice")
    res = ActionResult(
        action_id=req.action_id,
        action_name=req.action_name,
        tier=ActionTier.SAFE,
        approval_status=ApprovalStatus.AUTO_ALLOWED,
        execution_status=ExecutionStatus.SUCCESS,
        message="Opened Google Chrome.",
    )
    assert res.tier == ActionTier.SAFE


def test_three_level_permission_gate_enforces_tiers_and_blocks_unknown() -> None:
    gate = PermissionGate()

    # Level 1 - Safe auto-allowed
    tier, approval = gate.evaluate_automation_action("open_app")
    assert tier == ActionTier.SAFE
    assert approval == ApprovalStatus.AUTO_ALLOWED

    # Level 2 - Requires explicit confirmation
    with pytest.raises(PermissionDeniedError):
        gate.evaluate_automation_action("move_file", user_confirmed=False)
    tier2, approval2 = gate.evaluate_automation_action("move_file", user_confirmed=True)
    assert tier2 == ActionTier.CONFIRM
    assert approval2 == ApprovalStatus.CONFIRMED

    # Level 3 - Restricted & permanently blocked dangerous actions
    for dangerous in (
        "run_shell",
        "run_powershell",
        "install_software",
        "modify_system_dir",
        "edit_registry",
        "shutdown_pc",
        "restart_pc",
        "access_sensitive_data",
    ):
        with pytest.raises(PermissionDeniedError):
            gate.evaluate_automation_action(dangerous, user_confirmed=True)

    # delete_file disabled unless explicitly enabled AND confirmed
    with pytest.raises(PermissionDeniedError):
        gate.evaluate_automation_action("delete_file", user_confirmed=True)
    with pytest.raises(PermissionDeniedError):
        gate.evaluate_automation_action(
            "delete_file",
            user_confirmed=False,
            allow_restricted_delete=True,
        )
    tier3, approval3 = gate.evaluate_automation_action(
        "delete_file",
        user_confirmed=True,
        allow_restricted_delete=True,
    )
    assert tier3 == ActionTier.RESTRICTED
    assert approval3 == ApprovalStatus.CONFIRMED

    # AI-invented / unknown action names must be rejected
    with pytest.raises(PermissionDeniedError):
        gate.evaluate_automation_action("arbitrary_ai_command", user_confirmed=True)


def test_filesystem_path_protection_and_traversal_blocking(tmp_path: Path) -> None:
    approved_dir = tmp_path / "Desktop"
    approved_dir.mkdir()
    protected_dir = approved_dir / "SystemProtected"
    protected_dir.mkdir()

    safe_file = approved_dir / "notes.txt"
    assert (
        validate_approved_filesystem_path(
            safe_file,
            [approved_dir],
            protected_dirs=[protected_dir],
        )
        == safe_file.resolve()
    )

    # Path traversal out of approved root
    with pytest.raises(ValidationError):
        validate_approved_filesystem_path(
            approved_dir / ".." / "outside.txt",
            [approved_dir],
            protected_dirs=[protected_dir],
        )

    # Protected directory blocked even when inside approved root
    with pytest.raises(PermissionDeniedError):
        validate_approved_filesystem_path(
            protected_dir / "secret.ini",
            [approved_dir],
            protected_dirs=[protected_dir],
        )

    # Real Windows protected directory blocked
    with pytest.raises(PermissionDeniedError):
        validate_approved_filesystem_path(
            Path("C:/Windows/System32/cmd.exe"),
            [approved_dir],
        )


def test_application_allowlist_and_shell_blocking() -> None:
    allowlist = default_allowed_apps()
    assert validate_allowed_app("VS Code", allowlist).key == "vscode"
    assert validate_allowed_app("chrome", allowlist).executable == "chrome.exe"

    with pytest.raises(PermissionDeniedError):
        validate_allowed_app("powershell.exe", allowlist)

    with pytest.raises(PermissionDeniedError):
        validate_allowed_app("notepad & calc", allowlist)

    with pytest.raises(PermissionDeniedError) as shell_exc:
        reject_shell_command("Remove-Item -Recurse C:\\TopSecretPath")
    assert "Remove-Item" not in str(shell_exc.value)
    assert "TopSecretPath" not in str(shell_exc.value)


def test_external_https_url_validation() -> None:
    assert validate_external_https_url("https://www.google.com/search?q=nexa") == (
        "https://www.google.com/search?q=nexa"
    )
    for bad_url in (
        "http://example.com",
        "file:///C:/Windows/win.ini",
        "javascript:alert(1)",
        "https://user:secret@example.com",
        "https://127.0.0.1:8080",
    ):
        with pytest.raises(ValidationError):
            validate_external_https_url(bad_url)


def test_audit_log_repository_records_errors_and_queries(db_manager: DatabaseManager) -> None:
    repo = AuditLogRepository(db_manager)
    repo.log_action(
        action_id="a-1",
        action_name="open_app",
        target="chrome",
        permission_tier=ActionTier.SAFE.value,
        approval_status=ApprovalStatus.AUTO_ALLOWED.value,
        execution_status=ExecutionStatus.SUCCESS.value,
    )
    repo.log_action(
        action_id="a-2",
        action_name="run_powershell",
        target="rm -rf",
        permission_tier=ActionTier.RESTRICTED.value,
        approval_status=ApprovalStatus.BLOCKED.value,
        execution_status=ExecutionStatus.REJECTED.value,
        error_details="Blocked Level 3 restricted command.",
    )

    recent = repo.list_recent(limit=10)
    assert [r.action_id for r in recent] == ["a-2", "a-1"]
    assert recent[0].error_details == "Blocked Level 3 restricted command."

    # Audit log redacts passwords, PINs, API keys, URL query parameters, and bounds length
    repo.log_action(
        action_id="a-3",
        action_name="read_webpage",
        target="https://example.com/hook?api_key=sk-proj-secret123456789012345678",
        permission_tier=ActionTier.SAFE.value,
        approval_status=ApprovalStatus.AUTO_ALLOWED.value,
        execution_status=ExecutionStatus.REJECTED.value,
        error_details="Rejected password is SuperSecret99 and access_token=tok_abcdefghij1234",
    )
    redacted = repo.get_by_action_id("a-3")
    assert redacted is not None
    assert "sk-proj-secret" not in redacted.target
    assert "REDACTED_QUERY" in redacted.target
    assert "SuperSecret99" not in (redacted.error_details or "")
    assert "tok_abcdefghij1234" not in (redacted.error_details or "")
    assert "[REDACTED]" in (redacted.error_details or "")
