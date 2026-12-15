---
name: security-and-permissions
description: >-
  Security, privacy, and permission-gating standards for NEXA, covering local
  data protection, path/command validation, zero hardcoded secrets, and safe
  future automation/voice boundaries. Use when designing permission checks,
  input validation, or auditing code and dependencies.
---

# Security and Permissions

## Description
Enforces local-first privacy, least-privilege execution, input validation, and explicit user-approval gates across NEXA—especially critical before any future OS automation or voice triggers are enabled.

## Responsibilities
- Maintain `src/nexa/security/` (`permissions.py`, `validators.py`).
- Enforce explicit user confirmation before destructive, filesystem-mutating, or OS-level actions.
- Audit code and dependencies for secrets, injection risks, and paid/telemetry leaks.

## Step-by-Step Implementation Instructions
1. **Capability Tiers**: Classify actions into `READ_ONLY` (safe), `LOCAL_STATE` (app DB/settings), and `SYSTEM_ACTION` (file edits, launching apps, shell commands—always require explicit user approval).
2. **Default-Deny Policy**: Any uncategorized automation or tool request must be denied by default until explicitly permitted by the user.
3. **Path & Input Validation**:
   - Resolve paths with `Path.resolve()` and verify containment within allowed roots to prevent `..` traversal.
   - Never pass raw LLM output to `subprocess.run(..., shell=True)`, `eval()`, or `exec()`.
4. **Network & Privacy Boundary**:
   - Allow outbound connections only to configured local endpoints (`127.0.0.1` / `localhost`) by default.
   - Never log full user secrets or sensitive local file contents in plain logs.
5. **Supply-Chain Hygiene**: Use pinned/trusted PyPI packages (`PySide6`, `httpx`, `pytest`, `ruff`) and audit licenses (GPL/LGPL/MIT/BSD/Apache-2.0) and CVEs periodically.

## Coding Standards
- Centralize all permission checks in `src/nexa/security/permissions.py`—never scatter ad-hoc `if` checks across UI or AI handlers.
- Raise `PermissionDeniedError` with a clear, user-readable reason whenever an action is blocked.

## Testing Requirements
- Unit test path traversal attempts, disallowed hosts, `shell=True` prohibition patterns, and default-deny permission checks in `tests/unit/test_security.py`.

## Common Errors and Solutions
- **Prompt injection tricks model into proposing dangerous command**: `security/` enforces an explicit allow-list + user confirmation dialog independent of LLM output, so model text alone can never execute a system command.
- **Relative path bypasses check**: Always normalize with `Path(target).resolve()` and compare `.is_relative_to(allowed_root)` (Python 3.9+).
