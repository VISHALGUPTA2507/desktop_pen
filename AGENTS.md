# NEXA Project Rules

These rules apply across the entire `NEXA` repository workspace. Every agent and developer working on NEXA must follow them strictly.

## 1. Architecture & Modularity
- Follow strict layered separation:
  - `ui/` (PySide6 presentation) -> `core/` (controllers, app state, interfaces) -> `ai/` (provider manager + Ollama adapter), `storage/` (SQLite repositories), `security/` (permissions + validation), `voice/` (future), `automation/` (future).
- Keep the AI provider completely independent of the desktop UI. `ui/` must never import `ollama`, `httpx`, `requests`, or `sqlite3` directly; communicate through typed interfaces/protocols and signals/callbacks.
- Keep modules small, focused, and single-responsibility. Avoid circular imports.

## 2. Clean Python Standards
- Target **Python 3.11+** (verified compatible with local Python 3.14).
- Use full type hints (`from __future__ import annotations`, `typing.Protocol`, `dataclasses` / typed models), PEP 8 naming, and concise docstrings on every public class, function, and module.
- Use `pathlib.Path` instead of string path concatenation.
- Use standard `logging` (never `print()` in production modules) with rotating file logs and no sensitive payload logging.
- Keep functions small with shallow nesting and early returns. Never duplicate logic across modules.

## 3. Zero-Budget & Local-First Constraint
- **No paid API dependencies.** Never add SDKs, endpoints, or defaults requiring OpenAI, Anthropic, Google Cloud billing, or any paid SaaS API key.
- Use free, open-source libraries only (PySide6 LGPL, Ollama local runtime, standard-library `sqlite3`, `pytest`, `httpx`/`urllib`, `ruff`, PyInstaller).
- Default local LLM target is **Qwen2.5 1.5B** (`qwen2.5:1.5b`) via local Ollama (`http://127.0.0.1:11434`), replaceable via config without code changes.

## 4. Memory & Hardware Efficiency (8 GB RAM / 4 GB VRAM)
- Design for a Windows laptop with ~8 GB total RAM and an NVIDIA GTX 1650 (4 GB VRAM).
- Stream LLM responses token-by-token instead of buffering large completions or retaining unbounded conversation histories in RAM.
- Bound in-memory caches, chat message widgets, and SQLite query limits (`LIMIT` + pagination).
- Never block the PySide6 GUI thread with network calls, model inference, or disk/DB I/O; offload to worker threads/async tasks with cancellation support.
- Avoid heavy dependencies (no PyTorch/TensorFlow/transformers in the desktop runtime unless explicitly requested for a future phase; let Ollama manage model weights).

## 5. Security & Credentials
- **No hardcoded credentials, tokens, API keys, or personal paths.**
- Validate all external inputs, file paths (prevent path traversal), and future tool/automation actions through the `security/` permission boundary before execution.
- Bind local integrations to `127.0.0.1` / `localhost` only; never expose unauthenticated listeners on `0.0.0.0`.
- Store user data locally inside standard user app-data or project-configured data directories with safe SQLite parameterized queries (never string-formatted SQL).

## 6. Testing & Verification Before Completion
- Never declare a task complete without writing/updating tests and running `pytest` after the final edit.
- All external dependencies (Ollama HTTP server, filesystem side effects, Qt GUI where headless) must be testable offline via fakes/mocks.
- Report only observed test results, exact file paths, and verified commands.

## 7. Safety & Workspace Hygiene
- **No destructive actions without explicit user approval** (deleting files, dropping tables, resetting git history, overwriting existing configs, or installing system-wide software/plugins).
- **No unnecessary project files.** Do not create throwaway scripts, duplicate docs, unused boilerplate, or temporary artifacts inside the repository.
- Check existing files before writing or modifying them.
