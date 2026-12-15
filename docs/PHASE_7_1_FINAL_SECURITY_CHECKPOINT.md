# NEXA – Phase 7.1 Final Security Checkpoint & Approval Readiness Report

**Date:** 2026-12-15
**Scope:** Phases 1–7.1 (Desktop Chat, Companion & Quick Chat, Local Voice STT/TTS, Automation Foundation/Intent Routing/System & App Control/Files/Browser, Personal Memory/Tasks/Reminders, Controlled Desktop Keyboard & Mouse Input, and Security Hardening)
**Target Environment:** Windows desktop (`Python 3.14.4`, `PySide6 6.12.1`, local `Ollama` `qwen2.5:1.5b`, SQLite WAL, CPU-based `faster-whisper` & `piper-tts`)

---

## 1. Executive Summary

An independent read-only security, architecture, regression, and Windows runtime verification checkpoint was completed across all NEXA subsystems after Phases 1–7.1.

- **Findings:** **0 Critical**, **0 High**, **1 Medium** (documented architectural limitation for external browsers), **2 Low**, **1 Informational**.
- **Code & Lint:** Ruff lint (`All checks passed!`) and Ruff format check (`108 files already formatted`) exited with code `0`.
- **Automated Tests:** All **219 offline tests** passed (`1` live integration test deselected) and the **1 live Ollama integration test** passed (`1 passed`), alongside all targeted Phase 5 (`45 passed`), Phase 6 (`20 passed`), and Security/Automation (`43 passed`) suites.
- **Real Windows Runtime:** Verified on the native Windows Qt platform (`windows`), live local Ollama (`qwen2.5:1.5b`), real Piper TTS (`en_US-lessac-medium` -> `Speaker (Realtek(R) Audio)`), Win32 `default_inspect_foreground_window()` fail-closed guard, SSRF loopback rejection without launching a browser, audit-log redaction, and `SoundDevice` microphone enumeration (`9` input devices detected).
- **Final Recommendation:** **APPROVAL READY**

---

## 2. Audit Scope

Reviewed repository configuration, rules, source modules, and test suites directly without modifying source code or tests:

- **Rules & Project Config:** [AGENTS.md](../AGENTS.md), [pyproject.toml](../pyproject.toml), [config.py](../src/nexa/core/config.py), [app.py](../src/nexa/app.py)
- **Security Layer:** [permissions.py](../src/nexa/security/permissions.py), [validators.py](../src/nexa/security/validators.py)
- **Automation & Intent Layer:** [policy.py](../src/nexa/automation/policy.py), [registry.py](../src/nexa/automation/registry.py), [fast_path.py](../src/nexa/automation/fast_path.py), [intent_router.py](../src/nexa/automation/intent_router.py), [coordinator.py](../src/nexa/automation/coordinator.py), [input_control.py](../src/nexa/automation/input_control.py), [file_service.py](../src/nexa/automation/file_service.py), [browser_service.py](../src/nexa/automation/browser_service.py), [system_service.py](../src/nexa/automation/system_service.py)
- **Phase 5 Personal Domain:** [service.py (memory)](../src/nexa/memory/service.py), [service.py (tasks)](../src/nexa/tasks/service.py), [service.py (reminders)](../src/nexa/reminders/service.py)
- **Voice, Storage & UI:** [models.py (voice)](../src/nexa/voice/models.py), [manager.py (voice)](../src/nexa/voice/manager.py), [db.py](../src/nexa/storage/db.py), [repositories.py](../src/nexa/storage/repositories.py), [automation_dialog.py](../src/nexa/ui/automation_dialog.py), [automation_turn.py](../src/nexa/ui/automation_turn.py), [main_window.py](../src/nexa/ui/main_window.py), [quick_chat_popup.py](../src/nexa/ui/companion/quick_chat_popup.py), [settings.py](../src/nexa/ui/companion/settings.py)

---

## 3. Security Findings Table

| Finding ID | Severity | Affected File & Function | Reproducible Evidence | Actual Security Impact | Recommended Action | Blocks Phase 7.1? |
| --- | --- | --- | --- | --- | --- | --- |
| `SEC-71-01` | **Medium** | [browser_service.py](../src/nexa/automation/browser_service.py#L361-L389) (`SafeBrowserService.open_website`) | Preflight resolves DNS via `validate_public_https_url(..., resolve_dns=True)` and blocks loopback/private/metadata IPs, then launches external Chrome/default browser (`_launch_browser_url`). Direct `httpx` fetches (`read_webpage`, `download_file`) use `_PublicIPOnlyNetworkBackend` ([L87-L141](../src/nexa/automation/browser_service.py#L87-L141)) which pins validated public IPs. | The external OS browser performs its own DNS lookup after NEXA's preflight check, so browser-side time-of-use DNS rebinding cannot be prevented from outside the browser process. Documented honestly in docstring and Phase 7.1 hardening. | Retain internal IP-pinned `_PublicIPOnlyNetworkBackend` for all NEXA-fetched traffic and treat browser launches as untrusted external DNS resolutions. | **No** (mitigated & accepted OS architectural limit) |
| `SEC-71-02` | **Low** | [validators.py](../src/nexa/security/validators.py#L78-L125) (`_SENSITIVE_MEMORY_PATTERNS`, `_reject_sensitive_text`, `sanitize_audit_text`) | Rejects known key prefixes (`sk-`, `AIza`, `ghp_`, `github_pat_`, `AKIA`, JWTs), labeled `password`/`pin`/`otp`/`api_key`/`cvv` tokens, and Luhn-passing 13–19 digit card candidates across memory, tasks, reminders, desktop input, and audit redaction. | Unlabeled arbitrary strings (e.g., standalone custom passphrases without recognizable key prefixes or labels) are not automatically classified as secrets by deterministic regex/Luhn checks. | Educate users not to paste raw unlisted credentials into tasks/memories; keep deterministic rule set lightweight without heavy NER/LLM classifiers. | **No** |
| `SEC-71-03` | **Low** | [coordinator.py](../src/nexa/automation/coordinator.py#L599-L643) (`AutomationCoordinator._run_with_timeout`) | Uses `ThreadPoolExecutor(max_workers=1)` with `_CombinedCancelEvent` and `executor.shutdown(wait=False, cancel_futures=True)` when timeout fires. | Avoids unsafe OS thread termination (`TerminateThread`), meaning a blocking third-party/OS call that does not poll `cancel_event` stops returning to UI immediately on timeout but finishes its OS wait on the daemon worker. Verified handlers (`type_text`, `click_mouse`, `download_file`, `copy_file`, etc.) poll `effective_cancel`. | Keep cooperative `cancel_event` polling inside all long-running Phase 7.2+ handlers. | **No** |
| `SEC-71-04` | **Informational** | [db.py](../src/nexa/storage/db.py#L165-L173) (`DatabaseManager._apply_migrations`) | Calls `conn.executescript(sql)` before updating `PRAGMA user_version = {version};`. In Python `sqlite3`, `executescript()` commits any open transaction first and executes outside `with conn:`. | All v1–v3 DDL statements use `CREATE TABLE IF NOT EXISTS` and `CREATE INDEX IF NOT EXISTS` so partial failure recovery remains safe, though DDL + `user_version` are not in one atomic SQLite transaction. | Keep future migrations idempotent or execute individual statements via `conn.execute` inside `with conn:` if non-idempotent `ALTER TABLE` steps are introduced in Phase 7.2+. | **No** |

**Summary Counts:** Critical: `0` | High: `0` | Medium: `1` | Low: `2` | Informational: `1`.

---

## 4. Verification Evidence (18-Point Checklist)

1. **PermissionGate & Action Levels:** [permissions.py](../src/nexa/security/permissions.py#L21-L95) defaults `allow_system_actions=False`; `ACTION_TIERS` ([policy.py](../src/nexa/automation/policy.py#L7-L84)) enforces Level 1 (`SAFE`), Level 2 (`CONFIRM`), and Level 3 (`RESTRICTED`). Unknown actions raise `PermissionDeniedError`.
2. **Level 2 Confirmation Enforcement:** `AutomationTurnHelper` ([automation_turn.py](../src/nexa/ui/automation_turn.py)) invokes modal `AutomationConfirmationDialog` ([automation_dialog.py](../src/nexa/ui/automation_dialog.py#L51-L221)) with Cancel focused by default and all dynamic fields escaped with `html.escape()`. `AutomationCoordinator.execute_request()` re-checks `user_confirmed=True` independently.
3. **Level 3 Actions Blocked:** All 17 `ALWAYS_BLOCKED_ACTIONS` ([policy.py](../src/nexa/automation/policy.py#L86-L106)) and `delete_file` (`allow_recycle_bin_delete=False`) remain blocked in `ToolRegistry` (`set_enabled` raises `ActionValidationError`) and `PermissionGate`.
4. **Shell & PowerShell Blocking:** `run_shell` and `run_powershell` are disabled in `ToolRegistry`, permanently blocked in `ALWAYS_BLOCKED_ACTIONS`, and blocked by `reject_shell_command()` / `_SHELL_META_CHARS`. Repository grep confirmed zero `shell=True`, `0.0.0.0`, `os.system(`, `eval(`, or `exec(` calls; all internal `Popen`/`subprocess.run` calls pass `shell=False` and list args.
5. **Foreground App & Process Validation:** `WindowsInputController` verifies `hwnd`, `pid`, and `process_name` via `default_inspect_foreground_window()` ([input_control.py](../src/nexa/automation/input_control.py#L301-L334)) immediately before keyboard/mouse actions; fails closed for empty/non-allowlisted process names (`notepad` only).
6. **Password-Field & Elevated-Process Protection:** `_check_pid_elevated()` ([input_control.py](../src/nexa/automation/input_control.py#L198-L229)) fails closed on `OpenProcess`/`OpenProcessToken`/`GetTokenInformation`; `_check_password_focus()` ([L231-L265](../src/nexa/automation/input_control.py#L231-L265)) blocks sensitive processes (`consent.exe`, `credentialuibroker.exe`, `lockapp.exe`, `logonui.exe`, `lsass.exe`, `taskmgr.exe`), sensitive window titles, `_ES_PASSWORD`, and `_EM_GETPASSWORDCHAR`.
7. **Keyboard & Mouse Input Validation:** `validate_safe_input_text` (rejects control newlines, shell tokens, >1000 chars, sensitive patterns), `validate_allowlisted_key`, `validate_allowlisted_hotkey` (`ctrl+a/c/v/x/z/y/s/f/n` only), and `validate_mouse_coordinates` (virtual screen + Notepad window rect check) enforce strict input boundaries.
8. **File Path Traversal & Approved Roots:** `validate_approved_filesystem_path()` and `_check_symlink_chain()` ([validators.py](../src/nexa/security/validators.py#L299-L364)) confine I/O to `approved_roots` (`Desktop`, `Documents`, `Downloads`, `Pictures`) and reject null bytes, symlink escapes, and protected directories (`C:\Windows`, `Program Files`, `.ssh`, `.aws`, `.gnupg`, Chrome/Edge `User Data`, etc.).
9. **Safe File Ops, Cancellation & Overwrite Protection:** `SafeFileService` ([file_service.py](../src/nexa/automation/file_service.py)) re-validates paths immediately before I/O, supports `cancel_event`, stages transfers in `.nexa_part` temp files cleaned up on abort, rejects overwriting existing targets, caps document reads at `2 MB`, and leaves permanent delete disabled.
10. **Browser URL Validation, SSRF & Private-IP Protection:** `validate_public_https_url` + `validate_public_ip` block non-HTTPS, embedded creds, internal suffixes, metadata hosts, loopback, private, link-local, CGNAT, and mapped IPv6 ranges; `SafeBrowserService` pins public IPs via `_PublicIPOnlyNetworkBackend`, validates up to `5` redirects manually, blocks `DANGEROUS_DOWNLOAD_EXTENSIONS`, streams `64 KB` chunks to `.nexa_part` (`25 MB` max), and isolates `<untrusted_webpage_data>` directly in Ollama summarization.
11. **DNS Validation & Browser Rebinding:** Verified `open_website` calls `validate_public_https_url(..., resolve_dns=True)` and fails closed if DNS fails or returns non-public IPs; external-browser DNS rebinding limitation explicitly documented (`SEC-71-01`).
12. **Memory Consent & Sensitive Filtering:** `MemoryService` ([service.py](../src/nexa/memory/service.py)) enforces explicit consent on both `remember_memory` and `update_memory`, applies `validate_safe_memory_content` prior to persistence, and relies on deterministic non-question directives in `IntentRouter` (`_has_explicit_memory_intent`) plus `Coordinator` checks (`user_confirmed or request.explicit_user_consent`) so casual chat/questions never write memories.
13. **Task & Reminder Sensitive-Content Validation:** `_validate_title`, `_validate_description`, and `_validate_message` in `TaskService` and `ReminderService` invoke `reject_sensitive_content()` before any write.
14. **Audit-Log Redaction & Safe Errors:** `AutomationCoordinator._safe_audit_log` ([coordinator.py](../src/nexa/automation/coordinator.py#L964-L992)) sanitizes `target` (`max_length=200`) and `error_details` (`max_length=300`) with `sanitize_audit_text()`, scrubbing URL query parameters, secrets, and Luhn card numbers.
15. **Timeout, Cancellation & Duplicate-Action Prevention:** `_CombinedCancelEvent` ([coordinator.py](../src/nexa/automation/coordinator.py#L51-L84)) merges external cancellation and timeout cancellation; `_completed_input_ids` deque prevents Stage 6 replay by `action_id`; `action_audit_logs.action_id` `UNIQUE` constraint blocks duplicate audit IDs.
16. **STT/TTS Allowlists & Audio Lifecycle:** `validate_stt_model_name` (`SUPPORTED_STT_MODELS`) and `validate_tts_voice_name` (`SUPPORTED_PIPER_VOICES`) restrict models in [models.py](../src/nexa/voice/models.py#L10-L53); `VoiceManager` enforces `CapabilityTier.VOICE_INPUT` with `explicit_user_action=True` (no always-listening/wake-word), `_audio_io_lock` half-duplex exclusivity, and idle model unloading.
17. **SQLite Migrations & Parameterized Queries:** `DatabaseManager` enables `PRAGMA foreign_keys = ON`, `WAL`, and `busy_timeout = 5000`; `repositories.py` uses parameterized `?` SQL throughout with `LIMIT`/`OFFSET` bounds, atomic `claim_due_reminder`, and `ON DELETE SET NULL` for `reminders.task_id`.
18. **GUI-Thread Separation & Worker Safety:** `ui/` grep confirmed zero direct imports of `ollama`, `httpx`, `requests`, or `sqlite3`. Inference, intent classification, automation execution, and STT/TTS run on `QThread` workers / background audio threads; `ScreenshotCaptureBridge` safely executes screen capture on the GUI thread via `QueuedConnection`.

---

## 5. Regression Test Results

All commands executed against the final unmodified codebase inside the project `.venv`:

| Check | Exact Command | Exit Code | Result | Duration |
| --- | --- | --- | --- | --- |
| Ruff Lint | `.\.venv\Scripts\python.exe -m ruff check src tests` | `0` | `All checks passed!` (`0` errors) | — |
| Ruff Format | `.\.venv\Scripts\python.exe -m ruff format --check src tests` | `0` | `108 files already formatted` | — |
| Complete Offline Pytest | `$env:QT_QPA_PLATFORM='offscreen'; .\.venv\Scripts\python.exe -m pytest -m "not integration" -v` | `0` | `219 passed, 0 failed, 0 skipped, 1 deselected` | `9.60s` |
| Live Ollama Integration | `.\.venv\Scripts\python.exe -m pytest -m integration -v` | `0` | `1 passed, 0 failed, 0 skipped, 219 deselected` | `5.29s` |
| Phase 5 Suite | `$env:QT_QPA_PLATFORM='offscreen'; .\.venv\Scripts\python.exe -m pytest tests/unit/test_phase5_memory_service.py tests/unit/test_phase5_task_service.py tests/unit/test_phase5_reminders.py tests/unit/test_phase5_datetime_parser.py tests/unit/test_phase5_storage_security.py tests/unit/test_phase5_stage5_integration.py -v` | `0` | `45 passed, 0 failed, 0 skipped` | `1.78s` |
| Phase 6 Input Suite | `$env:QT_QPA_PLATFORM='offscreen'; .\.venv\Scripts\python.exe -m pytest tests/unit/test_phase6_input_security.py tests/unit/test_phase6_input_control.py tests/unit/test_phase6_mouse_control.py tests/unit/test_phase6_stage6_4_integration.py -v` | `0` | `20 passed, 0 failed, 0 skipped` | `1.45s` |
| Security & Stage 3/5 Suite | `$env:QT_QPA_PLATFORM='offscreen'; .\.venv\Scripts\python.exe -m pytest tests/unit/test_security.py tests/unit/test_automation_foundation.py tests/unit/test_automation_stage5.py tests/unit/test_automation_stage3.py -v` | `0` | `43 passed, 0 failed, 0 skipped` | `1.28s` |

*(Note: An intermediate multi-command batch `task-3361` stalled past 60s before finishing cleanly when each pytest batch ran separately above; no test assertions were modified or weakened.)*

---

## 6. Windows Runtime Verification

Separately from `offscreen`/mocked tests, real Windows runtime checks executed against the live Windows Qt platform, local `Ollama` (`http://127.0.0.1:11434`, `qwen2.5:1.5b`), real Piper TTS audio hardware, and Win32 APIs (using an isolated temporary `NEXA_DATA_DIR` so personal user data remained untouched):

1. **Real Desktop App + Chat + Task/Reminder + Piper TTS (`task-3281`, Exit Code `0`):**
   - **Launch:** Native `QGuiApplication.platformName() == "windows"`, `MainWindow` and `CompanionWindow` visible.
   - **Main Chat & Quick Chat Activities:** `"Teach me Python"` executed as educational chat via live `qwen2.5:1.5b` in both Full Chat and Quick Chat with synced bubbles (`4` total, zero duplicates) and **0** SQLite tasks created.
   - **Explicit Task & Reminder Creation:** `"Create a task to learn Python tomorrow"` created 1 SQLite task and refreshed `TasksPanel` (`[MEDIUM] #1 learn Python (pending | due: 2026-12-16 09:00)`); `"Remind me to study SQL tomorrow at 9 AM"` created 1 reminder and refreshed `RemindersPanel` (`#1 study SQL (scheduled | 2026-12-16 09:00)`) without touching tasks.
   - **Voice TTS Output:** Toggling `Speak: ON` loaded `en_US-lessac-medium` on CPU, played `466,944` bytes (`22050Hz, 2ch`) over `Speaker (Realtek(R) Audio)`, emitted `SPEAKING_EVENTS: [True, False]`, and emitted zero `voice_error` signals while `"Explain machine learning in two sentences"` streamed as chat with `0` tasks added.
2. **Real Windows Security & Audio Device Checks (Exit Code `0`):**
   - **Unauthorized & Blocked Actions:** `'Open chrome && calc'`, `'Press Alt+F4 in Notepad'`, `'Type hello into Chrome'`, and `'List files in C:\Windows\System32'` all returned `IntentKind.REJECTED`; direct coordinator `run_shell` returned `ApprovalStatus.BLOCKED` / `ExecutionStatus.REJECTED`.
   - **Confirmation Denial:** Unconfirmed `type_text` returned `denied` / `rejected`; `record_user_denied()` persisted `denied` / `rejected` audit entry.
   - **Win32 Foreground Fail-Closed Guard:** `default_inspect_foreground_window()` detected `Antigravity.exe` (`elevated=False`, `pw=False`), and `coord.execute_request(..., user_confirmed=True)` rejected typing (`Active window is 'Antigravity.exe', not approved target Notepad.`).
   - **SSRF Loopback Rejection:** `open_website("https://127.0.0.1/test")` failed cleanly (`Blocked internal or metadata host '127.0.0.1'.`) without launching any browser.
   - **Audit Privacy:** `create_task` containing a synthetic `sk-` API key test fixture was rejected before DB write, and verification across all `6` audit rows confirmed absence of the test secret from `target` and `error_details`.
   - **Microphone Hardware Enumeration:** `VoiceManager.list_input_devices()` succeeded non-blockingly and enumerated `9` Windows audio input devices (including `Microphone Array (Realtek(R) Audio)`).

---

## 7. Remaining Limitations

1. **External Browser DNS Rebinding (`SEC-71-01`):** Preflight DNS checks cannot bind sockets inside external `webbrowser` / Chrome processes; an attacker controlling short-TTL DNS could rebind between preflight and Chrome's own DNS resolution. (Direct `httpx` fetches inside NEXA remain protected by `_PublicIPOnlyNetworkBackend`.)
2. **Untested Live Interactive Microphone Capture & Elevated UAC Window Probing:** While `SoundDevice` enumerated 9 input devices and `faster-whisper` / `VoiceManager` passed mocked unit suites, live physical microphone voice recording -> STT transcription -> intent routing was not triggered interactively with spoken audio in this checkpoint, nor was live `SendInput` executed against a real elevated UAC/admin or real Notepad OS process during this read-only audit (verified via mocked Win32 APIs plus real fail-closed `Antigravity.exe` foreground inspection).
3. **Regex-Based Secret Detection Bounds (`SEC-71-02`):** Custom secrets without common token prefixes or password/key/PIN labels may bypass heuristic text rejection.
4. **Hardware Envelope (8 GB RAM / 4 GB VRAM):** Simultaneous Ollama (`qwen2.5:1.5b`), `faster-whisper`, and `piper-tts` rely on idle unloading (`60s` timer) and bounded contexts (`num_ctx=2048`, max `6000` history chars); sustained heavy multi-model desktop usage under memory pressure was not load-tested.
5. **Uncommitted Git Working Tree:** All Phases 1–7.1 directories (`.agents/`, `.gitignore`, `AGENTS.md`, `pyproject.toml`, `src/`, `tests/`, `docs/`) remain untracked on `master` (`No commits yet`), matching the no-commit constraint of this checkpoint.

---

## 8. Risk Assessment

- **Overall Security Posture:** **Low Residual Risk** for a local-first single-user Windows desktop companion.
- No privilege-escalation, arbitrary shell execution, unconfirmed desktop input, UI rich-text injection, silent memory exfiltration, or SQL injection vectors were found. Every mutating desktop action (`type_text`, `press_key`, `send_hotkey`, `click_mouse`, `write_notepad_note`, file writes, `download_file`, destructive deletes) sits behind fail-closed `PermissionGate`, `ToolRegistry`, and modal Level 2 confirmation boundaries.

---

## 9. Phase 7.1 Approval Recommendation

**RECOMMENDATION: APPROVAL READY**

All Phase 7.1 security hardening requirements and Phases 1–6 regressions are verified, zero Critical or High findings exist, and all Medium/Low/Informational items are documented with explicit controls and boundaries.

---

## 10. Explicit Conditions Before Beginning Phase 7.2

1. Do not relax `PermissionGate`, `ToolRegistry`, `ACTION_TIERS`, `ALWAYS_BLOCKED_ACTIONS`, `AutomationConfirmationDialog` escaping, or `validate_public_https_url` / `_PublicIPOnlyNetworkBackend` when adding Phase 7.2 functionality.
2. Any new Phase 7.2 background scheduler/proactive/automation capability must reuse `PermissionGate`, `AutomationCoordinator`, explicit confirmation policies, and `sanitize_audit_text` audit logging.
3. If Phase 7.2 introduces schema v4 migrations with non-idempotent DDL (`ALTER TABLE`, data backfills), replace `executescript()` in `DatabaseManager._apply_migrations()` with explicit transactional statements inside `with conn:`.
4. Before releasing or merging to main, perform one manual interactive check on Windows covering spoken microphone capture -> STT -> `IntentRouter` and real user-confirmed `type_text` into an open focused `notepad.exe` window.
