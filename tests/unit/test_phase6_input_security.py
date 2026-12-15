"""Stage 6.1 tests for input config, validators, policy, ToolRegistry, and IntentRouter."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest

from nexa.ai.base import AIHealthStatus, AIProvider, AIRequestOptions, AIStreamChunk, ChatMessage
from nexa.ai.manager import ProviderManager
from nexa.automation.coordinator import AutomationCoordinator
from nexa.automation.intent_router import IntentKind, IntentRouter
from nexa.automation.models import ActionRequest, ActionTier, ApprovalStatus, ExecutionStatus
from nexa.automation.policy import ACTION_TIERS, ALWAYS_BLOCKED_ACTIONS
from nexa.automation.registry import default_tool_registry
from nexa.core.config import AIConfig, AppConfig, AutomationConfig, default_allowed_apps
from nexa.core.exceptions import ActionValidationError, PermissionDeniedError, ValidationError
from nexa.security.permissions import PermissionGate
from nexa.security.validators import (
    validate_allowlisted_hotkey,
    validate_allowlisted_key,
    validate_approved_input_app,
    validate_mouse_coordinates,
    validate_safe_input_text,
)
from nexa.storage.db import DatabaseManager
from nexa.storage.repositories import AuditLogRepository


class _ScriptedProvider(AIProvider):
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)

    @property
    def provider_name(self) -> str:
        return "scripted"

    def health_check(self, model: str) -> AIHealthStatus:
        return AIHealthStatus(
            available=True, provider_name=self.provider_name, model=model, model_ready=True
        )

    def list_models(self) -> list[str]:
        return ["qwen2.5:1.5b"]

    def chat(
        self,
        messages: Sequence[ChatMessage],
        options: AIRequestOptions,
        cancel_event: threading.Event | None = None,
    ) -> str:
        return self._responses.pop(0)

    def chat_stream(
        self,
        messages: Sequence[ChatMessage],
        options: AIRequestOptions,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[AIStreamChunk]:
        yield AIStreamChunk(content="ok", done=True, model=options.model)


def _make_router(
    tmp_path: Path,
    responses: list[str],
    *,
    max_input_chars: int = 1000,
) -> IntentRouter:
    mgr = ProviderManager(default_provider="scripted")
    mgr.register(_ScriptedProvider(responses), set_active=True)
    cfg = AutomationConfig(
        screenshots_dir=(tmp_path / "screenshots").resolve(),
        approved_roots=((tmp_path / "approved").resolve(),),
        max_input_chars=max_input_chars,
    )
    return IntentRouter(
        provider_manager=mgr,
        ai_config=AIConfig(),
        automation_config=cfg,
        permission_gate=PermissionGate(allow_system_actions=False),
    )


def test_automation_config_input_defaults_and_bounds(tmp_path: Path) -> None:
    cfg = AutomationConfig(screenshots_dir=tmp_path / "shots")
    assert cfg.allowed_input_apps == ("notepad",)
    assert cfg.max_input_chars == 1000

    clamped_low = AutomationConfig(screenshots_dir=tmp_path / "shots", max_input_chars=0)
    assert clamped_low.max_input_chars == 1
    clamped_high = AutomationConfig(screenshots_dir=tmp_path / "shots", max_input_chars=99999)
    assert clamped_high.max_input_chars == 4000

    with pytest.raises(ValidationError):
        AutomationConfig(screenshots_dir=tmp_path / "shots", max_input_chars=True)
    with pytest.raises(ValidationError):
        AutomationConfig(screenshots_dir=tmp_path / "shots", allowed_input_apps=())
    with pytest.raises(ValidationError):
        AutomationConfig(screenshots_dir=tmp_path / "shots", allowed_input_apps=("powershell",))


def test_input_text_validator_bounds_shell_tokens_and_secrets() -> None:
    assert validate_safe_input_text("Hello Notepad!") == "Hello Notepad!"

    with pytest.raises(ValidationError):
        validate_safe_input_text("   ")
    with pytest.raises(ValidationError):
        validate_safe_input_text("abc\x00def")
    with pytest.raises(ValidationError):
        validate_safe_input_text("bell\x07char")
    with pytest.raises(ValidationError):
        validate_safe_input_text("x" * 101, max_length=100)

    for bad_cmd in ("hello && calc.exe", "echo ok; rm -rf", "line1\nline2", "$(whoami)", "`dir`"):
        with pytest.raises(PermissionDeniedError):
            validate_safe_input_text(bad_cmd)

    for secret in (
        "my password is SuperSecret99",
        "api_key=sk-proj-1234567890abcdefghij",
        "otp is 482910",
        "card number 4111 1111 1111 1111",
    ):
        with pytest.raises(PermissionDeniedError):
            validate_safe_input_text(secret)


def test_key_hotkey_coordinate_and_app_validators() -> None:
    assert validate_allowlisted_key("Return") == "enter"
    assert validate_allowlisted_key("esc") == "escape"
    assert validate_allowlisted_key("del") == "delete"
    for blocked_key in ("win", "lwin", "f4", "printscreen", "capslock", "enter;calc"):
        with pytest.raises(PermissionDeniedError):
            validate_allowlisted_key(blocked_key)
    with pytest.raises(ValidationError):
        validate_allowlisted_key("   ")

    assert validate_allowlisted_hotkey("Control + S") == "ctrl+s"
    assert validate_allowlisted_hotkey("CTRL+Z") == "ctrl+z"
    for dangerous_combo in (
        "alt+f4",
        "alt+tab",
        "win+r",
        "win+l",
        "ctrl+alt+del",
        "ctrl+shift+esc",
        "a",
    ):
        with pytest.raises(PermissionDeniedError):
            validate_allowlisted_hotkey(dangerous_combo)

    assert validate_mouse_coordinates(420, 310, button="DOUBLE") == (420, 310, "double")
    with pytest.raises(ValidationError):
        validate_mouse_coordinates(-1, 10)
    with pytest.raises(ValidationError):
        validate_mouse_coordinates(9000, 10)
    with pytest.raises(ValidationError):
        validate_mouse_coordinates(True, 10)
    with pytest.raises(ValidationError):
        validate_mouse_coordinates(10, 10, button="middle")

    allowlist = default_allowed_apps()
    assert validate_approved_input_app("notepad", allowlist, ("notepad",)).key == "notepad"
    with pytest.raises(PermissionDeniedError):
        validate_approved_input_app("chrome", allowlist, ("notepad",))
    with pytest.raises(PermissionDeniedError):
        validate_approved_input_app("powershell.exe", allowlist, ("notepad",))


def test_phase6_policy_tool_registry_and_permission_gate() -> None:
    registry = default_tool_registry()
    gate = PermissionGate(allow_system_actions=False)

    for action in ("type_text", "press_key", "send_hotkey", "click_mouse"):
        assert ACTION_TIERS[action] == ActionTier.CONFIRM
        spec = registry.get(action)
        assert spec is not None
        assert spec.tier == ActionTier.CONFIRM
        assert spec.requires_confirmation is True
        assert spec.enabled is True
        with pytest.raises(PermissionDeniedError):
            gate.evaluate_automation_action(action, user_confirmed=False)
        tier, approval = gate.evaluate_automation_action(action, user_confirmed=True)
        assert tier == ActionTier.CONFIRM
        assert approval == ApprovalStatus.CONFIRMED

    for blocked in ("type_password", "run_keyboard_macro", "inject_elevated_input"):
        assert ACTION_TIERS[blocked] == ActionTier.RESTRICTED
        assert blocked in ALWAYS_BLOCKED_ACTIONS
        spec = registry.get(blocked)
        assert spec is not None
        assert spec.enabled is False
        with pytest.raises(ActionValidationError):
            registry.set_enabled(blocked, True)
        with pytest.raises(PermissionDeniedError):
            gate.evaluate_automation_action(blocked, user_confirmed=True)


def test_intent_router_validates_stage6_actions_and_blocks_bypass_attempts(tmp_path: Path) -> None:
    valid_payloads = [
        json.dumps(
            {
                "intent": "type_text",
                "arguments": {"text": "Hello from NEXA"},
                "confidence": 0.96,
            }
        ),
        json.dumps(
            {
                "intent": "press_key",
                "arguments": {"key": "return", "repeat": 2},
                "confidence": 0.95,
            }
        ),
        json.dumps(
            {
                "intent": "send_hotkey",
                "arguments": {"keys": "Control + S", "app_name": "notepad"},
                "confidence": 0.94,
            }
        ),
        json.dumps(
            {
                "intent": "click_mouse",
                "arguments": {"x": 200, "y": 300, "app_name": "notepad", "button": "left"},
                "confidence": 0.95,
            }
        ),
    ]
    router = _make_router(tmp_path, valid_payloads)

    # All 4 valid LLM proposals MUST require Level 2 user confirmation before execution
    r_type = router.route("Insert greeting into my notes", user_confirmed=False)
    assert r_type.kind == IntentKind.ACTION
    assert r_type.tier == ActionTier.CONFIRM
    assert r_type.requires_confirmation is True
    assert r_type.approval_status is None
    assert r_type.request is not None
    assert r_type.request.params == {"text": "Hello from NEXA", "app_name": "notepad"}
    assert r_type.request.target == "notepad"

    r_key = router.route("Send carriage return twice to editor", user_confirmed=True)
    assert r_key.kind == IntentKind.ACTION
    assert r_key.requires_confirmation is False
    assert r_key.approval_status == ApprovalStatus.CONFIRMED
    assert r_key.request is not None
    assert r_key.request.params == {"key": "enter", "repeat": 2, "app_name": "notepad"}

    r_hotkey = router.route("Save my notepad file via shortcut", user_confirmed=False)
    assert r_hotkey.kind == IntentKind.ACTION
    assert r_hotkey.requires_confirmation is True
    assert r_hotkey.request is not None
    assert r_hotkey.request.params == {"keys": "ctrl+s", "app_name": "notepad"}

    r_click = router.route("Tap editor coordinate 200 by 300", user_confirmed=False)
    assert r_click.kind == IntentKind.ACTION
    assert r_click.requires_confirmation is True
    assert r_click.request is not None
    assert r_click.request.params == {"x": 200, "y": 300, "app_name": "notepad", "button": "left"}

    # Malicious, oversized, unapproved, spoofed, and restricted proposals must be REJECTED
    malicious_payloads = [
        json.dumps(
            {
                "intent": "type_text",
                "arguments": {"text": "hello", "app_name": "chrome"},
                "confidence": 0.99,
            }
        ),
        json.dumps(
            {
                "intent": "type_text",
                "arguments": {"text": "hello", "app_name": "powershell.exe"},
                "confidence": 0.99,
            }
        ),
        json.dumps(
            {
                "intent": "type_text",
                "arguments": {"text": "A" * 60, "app_name": "notepad"},
                "confidence": 0.99,
            }
        ),
        json.dumps(
            {
                "intent": "type_text",
                "arguments": {"text": "echo hi && powershell"},
                "confidence": 0.99,
            }
        ),
        json.dumps(
            {
                "intent": "type_text",
                "arguments": {"text": "my password is SecretPassword99"},
                "confidence": 0.99,
            }
        ),
        json.dumps(
            {
                "intent": "send_hotkey",
                "arguments": {"keys": "alt+f4"},
                "confidence": 0.99,
            }
        ),
        json.dumps(
            {
                "intent": "send_hotkey",
                "arguments": {"keys": "ctrl+alt+del"},
                "confidence": 0.99,
            }
        ),
        json.dumps(
            {
                "intent": "press_key",
                "arguments": {"key": "win", "repeat": 1},
                "confidence": 0.99,
            }
        ),
        json.dumps(
            {
                "intent": "press_key",
                "arguments": {"key": "enter", "repeat": 99},
                "confidence": 0.99,
            }
        ),
        json.dumps(
            {
                "intent": "click_mouse",
                "arguments": {"x": -10, "y": 50, "app_name": "notepad"},
                "confidence": 0.99,
            }
        ),
        json.dumps(
            {
                "intent": "click_mouse",
                "arguments": {"x": True, "y": 50, "app_name": "notepad"},
                "confidence": 0.99,
            }
        ),
        json.dumps(
            {
                "intent": "type_password",
                "arguments": {"text": "secret"},
                "confidence": 0.99,
            }
        ),
        json.dumps(
            {
                "intent": "run_keyboard_macro",
                "arguments": {"macro": "win+r cmd"},
                "confidence": 0.99,
            }
        ),
        json.dumps(
            {
                "intent": "type_text",
                "arguments": {"text": "hi", "user_confirmed": True},
                "confidence": 0.99,
            }
        ),
    ]
    mal_router = _make_router(tmp_path, malicious_payloads, max_input_chars=50)
    for _ in malicious_payloads:
        blocked = mal_router.route("Do the thing")
        assert blocked.kind == IntentKind.REJECTED


def test_coordinator_supports_click_mouse_only_with_confirmation_in_stage6_3(
    tmp_path: Path,
) -> None:
    cfg = AppConfig(data_dir=tmp_path)
    db = DatabaseManager(cfg.storage.db_path)
    db.initialize()
    try:
        audit_repo = AuditLogRepository(db)
        coordinator = AutomationCoordinator(
            automation_config=cfg.automation,
            permission_gate=PermissionGate(allow_system_actions=False),
            audit_repository=audit_repo,
        )
        assert coordinator.is_supported_in_current_stage("click_mouse")
        res = coordinator.execute_request(
            ActionRequest(
                action_name="click_mouse",
                target="notepad",
                params={"x": 100, "y": 100, "app_name": "notepad"},
            ),
            user_confirmed=False,
        )
        assert res.execution_status == ExecutionStatus.REJECTED
        assert res.approval_status == ApprovalStatus.DENIED
        assert len(audit_repo.list_recent(limit=10)) == 1
    finally:
        db.close()
