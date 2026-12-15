---
name: software-testing-debugging
description: >-
  Testing, mocking, and debugging workflow for NEXA using pytest, ruff, and
  offline fakes for Ollama, SQLite, and PySide6. Use when writing unit or
  integration tests, diagnosing bugs, or verifying readiness before completion.
---

# Software Testing and Debugging

## Description
Ensures every NEXA feature is verified with automated `pytest` tests, deterministic offline doubles, and structured debugging before any milestone is marked complete.

## Responsibilities
- Maintain `tests/` mirroring `src/nexa/` (`tests/unit/`, `tests/integration/`).
- Provide reusable fixtures in `tests/conftest.py` (in-memory SQLite DB, fake `AIProvider`, headless Qt setup).
- Reproduce bugs with failing regression tests before applying fixes.

## Step-by-Step Implementation Instructions
1. **Test-First Bug Fixing**: When a bug is reported, write a minimal failing test reproducing it first, then fix the code and verify the test passes.
2. **Offline Unit Tests**: Use fake `AIProvider` implementations and `tmp_path` / `:memory:` SQLite so the entire unit test suite runs in <5 seconds with zero network or Ollama dependency.
3. **GUI Testing**: Run PySide6 widget tests with `QT_QPA_PLATFORM=offscreen` and `pytest-qt` (`qtbot`) to assert signals, text updates, and button states.
4. **Linting & Type Checks**: Run `ruff check` (and `mypy` if configured) alongside `pytest`.
5. **Evidence Rule**: Always run the full relevant test suite *after* the final edit and report exact counts and command output.

## Coding Standards
- Name test files `test_<module>.py` and test functions `test_<behavior>_when_<condition>`.
- Keep tests independent (no shared mutable state across tests).
- Never silence exceptions or weaken assertions (`assert True`) to make a test pass.

## Testing Requirements
- Minimum required checks before completing any Phase task:
  - `python -m pytest` passes with 0 failures.
  - `ruff check src tests` (once installed) passes with 0 errors.
- Separate live Ollama tests with `@pytest.mark.integration` so offline runs stay fast and reliable.

## Common Errors and Solutions
- **PySide6 tests hang waiting on event loop**: Ensure worker threads terminate cleanly and use `qtbot.waitSignal(..., timeout=2000)` with finite timeouts.
- **Tests accidentally hit real `%LOCALAPPDATA%` or live Ollama**: Always inject `tmp_path` DB paths and fake `AIProvider` in unit test fixtures.
