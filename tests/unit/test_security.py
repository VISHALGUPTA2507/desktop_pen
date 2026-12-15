"""Unit tests for NEXA security validators and permission gates."""

from __future__ import annotations

from pathlib import Path

import pytest

from nexa.core.exceptions import PermissionDeniedError, ValidationError
from nexa.security.permissions import CapabilityTier, PermissionGate
from nexa.security.validators import validate_local_endpoint, validate_safe_path


def test_validate_local_endpoint_allows_localhost_variants() -> None:
    assert validate_local_endpoint("http://127.0.0.1:11434/") == "http://127.0.0.1:11434"
    assert validate_local_endpoint("http://localhost:11434") == "http://localhost:11434"


def test_validate_local_endpoint_blocks_external_hosts() -> None:
    with pytest.raises(ValidationError):
        validate_local_endpoint("https://api.openai.com/v1")


def test_validate_local_endpoint_blocks_invalid_scheme() -> None:
    with pytest.raises(ValidationError):
        validate_local_endpoint("ftp://127.0.0.1:11434")


def test_validate_safe_path_allows_child_and_blocks_traversal(tmp_path: Path) -> None:
    allowed = tmp_path / "data"
    allowed.mkdir()
    safe_file = allowed / "notes.txt"
    assert validate_safe_path(safe_file, allowed) == safe_file.resolve()

    escaped = allowed / ".." / "secret.txt"
    with pytest.raises(ValidationError):
        validate_safe_path(escaped, allowed)


def test_permission_gate_denies_system_actions_by_default() -> None:
    gate = PermissionGate()
    gate.check("read_history", CapabilityTier.READ_ONLY)
    gate.check("save_message", CapabilityTier.LOCAL_STATE)
    with pytest.raises(PermissionDeniedError):
        gate.check("run_shell", CapabilityTier.SYSTEM_ACTION)
