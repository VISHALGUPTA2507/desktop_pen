---
name: windows-application-packaging
description: >-
  Workflow for packaging NEXA as a standalone Windows desktop executable in a
  later phase using PyInstaller without bloating RAM/disk or breaking assets.
  Use when preparing build specs, icon/QSS resource resolution, or portable
  Windows releases.
---

# Windows Application Packaging

## Description
Covers preparing NEXA for future Windows distribution with PyInstaller (`--onedir` preferred for fast startup and lower memory overhead) while keeping paths, assets, and Ollama runtime expectations clean.

## Responsibilities
- Maintain `nexa.spec` / build scripts when packaging phase begins.
- Ensure resource paths work both in dev mode (`src/nexa/`) and frozen mode (`sys._MEIPASS`).
- Verify clean startup on Windows without developer tools installed.

## Step-by-Step Implementation Instructions
1. **Frozen-Safe Resource Paths**: Write a single helper `get_resource_path(relative_path)` that checks `getattr(sys, "_MEIPASS", None)` before falling back to the package root.
2. **User Data Outside Install Dir**: Never write `nexa.db`, logs, or config next to the `.exe` (which may live in read-only `Program Files`); always write to `%LOCALAPPDATA%\NEXA\`.
3. **Prefer `--onedir` Over `--onefile`**: On 8 GB RAM Windows systems, `--onedir` starts much faster and avoids unpacking tens of MB of Qt DLLs into `%TEMP%` on every launch.
4. **Exclude Unused Qt Modules**: Exclude unused heavy Qt binaries (e.g., `QtWebEngine*`, `Qt3D*`, `QtMultimedia*` until needed) in the `.spec` file to keep bundle size small.
5. **Pre-Release Verification**: Run the built `.exe` from a clean folder and verify chat, SQLite persistence, and graceful "Ollama not running" messaging.

## Coding Standards
- Keep packaging configuration declarative in `build/` or `nexa.spec`—never commit build outputs (`dist/`, `build/`, `*.pyc`) to Git.
- Never bundle personal configs, `.db` files, or API keys in the executable.

## Testing Requirements
- Verify `get_resource_path` in unit tests under both normal and mocked `sys._MEIPASS`.
- Smoke-test the packaged `.exe` launch and clean exit before tagging a release.

## Common Errors and Solutions
- **Missing QSS/icons in `.exe`**: Data files weren't added to `datas=[]` in `nexa.spec` or code used relative `Path("assets/...")` instead of `get_resource_path(...)`.
- **Antivirus false positive on `--onefile`**: Switch to `--onedir` and avoid UPX compression if flagged by Windows Defender.
