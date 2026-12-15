---
name: pyside6-desktop-development
description: >-
  Guidelines for building the NEXA desktop UI with PySide6 (Qt for Python) on
  Windows, including responsive threading, signals/slots, memory-efficient chat
  widgets, and decoupling UI from AI and storage backends. Use when creating or
  modifying windows, dialogs, widgets, themes, or UI workers.
---

# PySide6 Desktop Development

## Description
Covers building a clean, responsive, low-memory Windows desktop interface for NEXA using PySide6, keeping presentation completely decoupled from AI inference and SQLite internals.

## Responsibilities
- Build main window, chat view, sidebar, settings/status bar, and system tray/desktop UX.
- Keep the GUI event loop (60 fps / responsive) free of blocking I/O.
- Communicate with `core/` controllers solely via Qt Signals/Slots and typed DTOs.

## Step-by-Step Implementation Instructions
1. **Decoupled Architecture**: UI classes receive a controller or service interface via constructor injection. Never import `ollama`, `httpx`, or `sqlite3` inside `src/nexa/ui/`.
2. **Thread-Safe Async Execution**: Run AI streaming and DB operations on `QThread` or `QThreadPool`/`QRunnable` workers that emit `Signal(str)` (token chunk), `Signal(object)` (completed response), and `Signal(str)` (user-friendly error).
3. **Cancellation & Shutdown**: Provide a "Stop" button connected to a cancellation token/flag and cleanly stop/wait on worker threads in `closeEvent`.
4. **Memory Efficiency (8 GB RAM)**:
   - Cap rendered chat history in the active widget or virtualize/paginate older turns.
   - Avoid loading heavy QWebEngineView unless strictly needed; prefer lightweight `QTextBrowser` / `QPlainTextEdit` / `QListView` with custom delegates.
5. **High-DPI & Windows Polish**: Enable clean Qt stylesheet (QSS) theming, keyboard shortcuts (`Enter` to send, `Shift+Enter` for newline), and readable font scaling.

## Coding Standards
- Inherit from `QMainWindow` / `QWidget` / `QObject` and always pass `parent` properly so Qt's object tree frees memory deterministically.
- Declare Qt Signals at class level (`chunk_received = Signal(str)`).
- Never mutate Qt widgets from a background thread; always emit signals to the main GUI thread.

## Testing Requirements
- Test UI widgets and signal/slot wiring using `pytest` + `pytest-qt` (`qtbot`) or `QT_QPA_PLATFORM=offscreen` in headless CI/sandbox runs.
- Mock/fake the AI controller so UI tests verify sending messages, streaming updates, error banners, and stop/cancel behavior deterministically.

## Common Errors and Solutions
- **UI freezes during Ollama reply**: Network/streaming ran on the main thread; move request execution into a `QThread` / `QRunnable` worker.
- **Crash on app exit (`QThread: Destroyed while thread is still running`)**: Override `closeEvent` to cancel active workers, call `thread.quit()`, and `thread.wait(3000)`.
- **Headless test failure (`could not connect to display`)**: Set environment variable `QT_QPA_PLATFORM=offscreen` when running `pytest` without a visible desktop session.
