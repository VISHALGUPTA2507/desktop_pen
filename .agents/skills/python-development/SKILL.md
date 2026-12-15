---
name: python-development
description: >-
  Standards and workflows for core Python 3.11+ development in NEXA, including
  virtual environments, project layout, typing, logging, configuration, and
  memory-efficient coding on Windows. Use when setting up Python modules,
  application wiring, dependencies, or refactoring core Python code.
---

# Python Development

## Description
Governs core Python engineering for NEXA: virtual environment setup, `src/` package layout, typing protocols, structured logging, error handling, and lightweight dependency management within 8 GB RAM constraints.

## Responsibilities
- Manage project structure (`src/nexa/`, `pyproject.toml`, `.venv`).
- Implement typed interfaces (`Protocol`, `dataclass`), configuration loading, and structured logging.
- Enforce zero-budget open-source dependencies and Windows compatibility.

## Step-by-Step Implementation Instructions
1. **Verify Python & Venv**: Always confirm the active interpreter (`python --version`) is Python 3.11+ and work inside the project `.venv` (never pollute global Python).
2. **Package Layout**: Place source under `src/nexa/` using an installable `pyproject.toml` (`pip install -e .[dev]`).
3. **Configuration**: Load settings from typed dataclasses (`AppConfig`) using `pathlib.Path` and environment/local JSON/TOML overrides—never hardcode user paths or secrets.
4. **Logging**: Configure `logging.handlers.RotatingFileHandler` under the user's app data or `logs/` directory with bounded file size (e.g., 2 MB x 3 backups) and a console handler for dev mode.
5. **Error Handling**: Define a small hierarchy of domain exceptions (`NexaError`, `ProviderUnavailableError`, `StorageError`, `PermissionDeniedError`) so UI and controllers handle failures cleanly without raw tracebacks.
6. **Resource Hygiene**: Use context managers (`with`), generators for streams, and explicit shutdown hooks (`close()`).

## Coding Standards
- Python 3.11+ with `from __future__ import annotations` and full type annotations on all functions and methods.
- PEP 8 formatting (`ruff check` / `ruff format`, 100-char line length).
- No `print()` in `src/`; use `logging.getLogger(__name__)`.
- Keep functions under ~40 lines with early returns and shallow nesting.

## Testing Requirements
- Every new module requires unit tests in `tests/` runnable via `pytest` without network or Ollama running.
- Run `pytest` and `ruff check` (when installed) after every change and report exact pass/fail counts.

## Common Errors and Solutions
- **Wrong Python picked up on Windows (`WindowsApps\python.exe` stub)**: Invoke the explicit `.venv\Scripts\python.exe` path or check `where.exe python` before creating the venv.
- **ImportError for `nexa` during pytest**: Install editable package (`python -m pip install -e .`) or configure `pythonpath = ["src"]` in `pyproject.toml`.
- **UnicodeEncodeError on Windows console**: Explicitly pass `encoding="utf-8"` on all `Path.read_text()`, `Path.write_text()`, `open()`, and log `RotatingFileHandler` calls.
