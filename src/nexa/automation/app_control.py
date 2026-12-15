"""Safe Windows application launch, detection, switching, and WM_CLOSE control."""

from __future__ import annotations

import ctypes
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import psutil

from nexa.core.config import AppAllowlistEntry
from nexa.core.exceptions import AutomationError
from nexa.security.validators import validate_allowed_app

logger = logging.getLogger(__name__)

_WM_CLOSE = 0x0010
_SW_RESTORE = 9

# Process names associated with allowlisted Windows apps (handles UWP & wrapper EXEs).
_PROCESS_NAMES_BY_APP_KEY: dict[str, tuple[str, ...]] = {
    "chrome": ("chrome.exe",),
    "vscode": ("code.exe",),
    "notepad": ("notepad.exe",),
    "calculator": ("calculatorapp.exe", "calc.exe", "applicationframehost.exe"),
    "explorer": ("explorer.exe",),
}

_WINDOW_TITLE_HINTS_BY_APP_KEY: dict[str, tuple[str, ...]] = {
    "calculator": ("calculator",),
    "vscode": ("visual studio code",),
    "notepad": ("notepad",),
    "chrome": ("google chrome", "chrome"),
}


@dataclass(frozen=True, slots=True)
class RunningAppInfo:
    """Normalized summary of a running desktop application or allowlisted app."""

    app_key: str
    display_name: str
    process_name: str
    pid: int
    window_title: str = ""
    hwnd: int = 0


@dataclass(frozen=True, slots=True)
class WindowHandleInfo:
    """Visible top-level window descriptor returned by platform enumeration."""

    hwnd: int
    pid: int
    process_name: str
    title: str


def _resolve_candidate_paths(entry: AppAllowlistEntry) -> list[Path]:
    """Return safe standard Windows install locations only for known allowlist executables."""
    exe_lower = entry.executable.lower()
    local_app_data = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local"))
    prog_files = Path(os.environ.get("PROGRAMFILES", "C:/Program Files"))
    prog_files_x86 = Path(os.environ.get("PROGRAMFILES(X86)", "C:/Program Files (x86)"))
    windir = Path(os.environ.get("WINDIR", "C:/Windows"))

    candidates: list[Path] = []
    explicit_path = Path(entry.executable)
    if explicit_path.is_absolute():
        candidates.append(explicit_path)

    if exe_lower == "chrome.exe":
        candidates.extend(
            [
                prog_files / "Google/Chrome/Application/chrome.exe",
                prog_files_x86 / "Google/Chrome/Application/chrome.exe",
                local_app_data / "Google/Chrome/Application/chrome.exe",
            ]
        )
    elif exe_lower in {"code.cmd", "code.exe"}:
        candidates.extend(
            [
                local_app_data / "Programs/Microsoft VS Code/Code.exe",
                local_app_data / "Programs/Microsoft VS Code/bin/code.cmd",
                prog_files / "Microsoft VS Code/Code.exe",
                prog_files / "Microsoft VS Code/bin/code.cmd",
            ]
        )
    elif exe_lower in {"notepad.exe", "explorer.exe"}:
        candidates.extend([windir / "System32" / entry.executable, windir / entry.executable])
    elif exe_lower == "calc.exe":
        candidates.append(windir / "System32/calc.exe")
    return candidates


def default_resolve_executable(entry: AppAllowlistEntry) -> Path | None:
    """Locate an allowlisted application executable without searching arbitrary paths."""
    resolved = shutil.which(entry.executable)
    if resolved:
        return Path(resolved)
    for candidate in _resolve_candidate_paths(entry):
        if candidate.is_file():
            return candidate
    return None


def default_spawn_process(exe_path: Path, args: Sequence[str]) -> int:
    """Launch an allowlisted executable directly with shell=False."""
    creationflags = 0
    if sys.platform == "win32":
        creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        if exe_path.suffix.lower() in {".cmd", ".bat"}:
            creationflags |= getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.Popen(
        [str(exe_path), *args],
        shell=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creationflags,
    )
    return int(proc.pid)


def _pid_process_map() -> dict[int, str]:
    """Build a bounded PID -> lowercase executable name map via psutil."""
    mapping: dict[int, str] = {}
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            pid = proc.info.get("pid")
            name = proc.info.get("name")
            if isinstance(pid, int) and isinstance(name, str) and name:
                mapping[pid] = name
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return mapping


def default_enumerate_windows() -> list[WindowHandleInfo]:
    """Enumerate visible top-level Windows desktop windows using user32."""
    if sys.platform != "win32":
        return []

    user32 = ctypes.windll.user32
    pid_names = _pid_process_map()
    handles: list[WindowHandleInfo] = []

    enum_proc_type = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

    def _callback(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True
        length = int(user32.GetWindowTextLengthW(hwnd))
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value.strip()
        if not title:
            return True
        pid_val = ctypes.c_ulong(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid_val))
        pid = int(pid_val.value)
        proc_name = pid_names.get(pid, "")
        handles.append(
            WindowHandleInfo(
                hwnd=int(hwnd),
                pid=pid,
                process_name=proc_name,
                title=title,
            )
        )
        return True

    user32.EnumWindows(enum_proc_type(_callback), 0)
    return handles


def default_focus_window(hwnd: int) -> bool:
    """Restore if minimized and bring a visible window handle to the foreground."""
    if sys.platform != "win32":
        return False
    user32 = ctypes.windll.user32
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, _SW_RESTORE)
    else:
        user32.ShowWindow(hwnd, 5)  # SW_SHOW
    if user32.SetForegroundWindow(hwnd):
        return True

    # Attach briefly to the current foreground thread to complete intentional handoff.
    fg_hwnd = int(user32.GetForegroundWindow() or 0)
    curr_tid = int(ctypes.windll.kernel32.GetCurrentThreadId())
    fg_tid = int(user32.GetWindowThreadProcessId(fg_hwnd, None)) if fg_hwnd else 0
    attached = False
    try:
        if fg_tid and fg_tid != curr_tid:
            attached = bool(user32.AttachThreadInput(curr_tid, fg_tid, True))
        user32.BringWindowToTop(hwnd)
        return bool(user32.SetForegroundWindow(hwnd))
    finally:
        if attached:
            user32.AttachThreadInput(curr_tid, fg_tid, False)


def default_post_wm_close(hwnd: int) -> bool:
    """Send safe WM_CLOSE so apps can prompt for unsaved work naturally."""
    if sys.platform != "win32":
        return False
    user32 = ctypes.windll.user32
    return bool(user32.PostMessageW(hwnd, _WM_CLOSE, 0, 0))


class WindowsAppController:
    """Safe allowlisted application control without shell execution or force-killing."""

    def __init__(
        self,
        allowed_apps: Mapping[str, AppAllowlistEntry],
        *,
        executable_resolver: Callable[
            [AppAllowlistEntry], Path | None
        ] = default_resolve_executable,
        process_spawner: Callable[[Path, Sequence[str]], int] = default_spawn_process,
        window_enumerator: Callable[[], list[WindowHandleInfo]] = default_enumerate_windows,
        process_enumerator: Callable[[], dict[int, str]] = _pid_process_map,
        window_focuser: Callable[[int], bool] = default_focus_window,
        window_closer: Callable[[int], bool] = default_post_wm_close,
        verify_chrome_launch: bool | None = None,
    ) -> None:
        self._allowed_apps = allowed_apps
        self._resolve_executable = executable_resolver
        self._spawn_process = process_spawner
        self._enum_windows = window_enumerator
        self._enum_processes = process_enumerator
        self._focus_window = window_focuser
        self._close_window = window_closer
        self._verify_chrome_launch = (
            (process_spawner is default_spawn_process)
            if verify_chrome_launch is None
            else verify_chrome_launch
        )

    def open_app(
        self, app_name: str, *, cancel_event: threading.Event | None = None
    ) -> dict[str, object]:
        """Launch an allowlisted desktop application using shell=False."""
        entry = validate_allowed_app(app_name, self._allowed_apps)
        if cancel_event is not None and cancel_event.is_set():
            raise AutomationError("Application launch cancelled.")

        exe_path = self._resolve_executable(entry)
        if exe_path is None:
            raise AutomationError(
                f"{entry.display_name} ({entry.executable}) is not installed or unavailable."
            )

        had_visible_window = False
        if entry.key == "chrome" and self._verify_chrome_launch:
            had_visible_window = bool(self._match_windows_for_entry(entry, self._enum_windows()))

        try:
            pid = self._spawn_process(exe_path, entry.args)
        except OSError as exc:
            raise AutomationError(f"Failed to launch {entry.display_name}: {exc}") from exc

        # On Windows Startup Boost, headless chrome.exe --no-startup-window can swallow
        # a bare launch without opening a window; retry cleanly with Default profile.
        if entry.key == "chrome" and self._verify_chrome_launch and not had_visible_window:
            visible = self._wait_for_app_window(entry, wait_seconds=1.8, cancel_event=cancel_event)
            if not visible:
                logger.info(
                    "Chrome launched with no visible window (background --no-startup-window); "
                    "retrying with --profile-directory=Default."
                )
                try:
                    pid = self._spawn_process(exe_path, ("--profile-directory=Default",))
                except OSError as exc:
                    raise AutomationError(f"Failed to launch {entry.display_name}: {exc}") from exc
                visible = self._wait_for_app_window(
                    entry, wait_seconds=2.2, cancel_event=cancel_event
                )
            if visible:
                self._focus_window(visible[0].hwnd)

        logger.info("Launched allowlisted app key=%s pid=%s", entry.key, pid)
        return {
            "app_key": entry.key,
            "display_name": entry.display_name,
            "executable": str(exe_path),
            "pid": pid,
            "message": f"Opened {entry.display_name}.",
        }

    def _wait_for_app_window(
        self,
        entry: AppAllowlistEntry,
        *,
        wait_seconds: float,
        cancel_event: threading.Event | None = None,
    ) -> list[WindowHandleInfo]:
        deadline = time.monotonic() + max(0.1, wait_seconds)
        while time.monotonic() < deadline:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError(f"Cancelled waiting for {entry.display_name} window.")
            windows = self._match_windows_for_entry(entry, self._enum_windows())
            if windows:
                return windows
            time.sleep(0.08)
        return []

    def list_running_apps(self, *, limit: int = 25) -> dict[str, object]:
        """Detect running allowlisted applications and visible top-level windows."""
        windows = self._enum_windows()
        pid_names = self._enum_processes()

        allowlisted_running: list[RunningAppInfo] = []
        seen_keys: set[str] = set()

        for key, entry in self._allowed_apps.items():
            matched_wins = self._match_windows_for_entry(entry, windows)
            if matched_wins:
                win = matched_wins[0]
                allowlisted_running.append(
                    RunningAppInfo(
                        app_key=key,
                        display_name=entry.display_name,
                        process_name=win.process_name or entry.executable,
                        pid=win.pid,
                        window_title=win.title,
                        hwnd=win.hwnd,
                    )
                )
                seen_keys.add(key)
                continue

            proc_names = _PROCESS_NAMES_BY_APP_KEY.get(key, (entry.executable.lower(),))
            # Avoid claiming ApplicationFrameHost alone means Calculator without a window match.
            non_host_names = tuple(n for n in proc_names if n != "applicationframehost.exe")
            for pid, proc_name in pid_names.items():
                if proc_name.lower() in non_host_names:
                    allowlisted_running.append(
                        RunningAppInfo(
                            app_key=key,
                            display_name=entry.display_name,
                            process_name=proc_name,
                            pid=pid,
                        )
                    )
                    seen_keys.add(key)
                    break

        visible_apps = [
            {
                "pid": win.pid,
                "process_name": win.process_name,
                "title": win.title,
            }
            for win in windows[: max(1, limit)]
        ]

        if allowlisted_running:
            names_text = ", ".join(item.display_name for item in allowlisted_running)
            summary = f"Running approved applications: {names_text}."
        elif visible_apps:
            top_names = ", ".join(item["title"] for item in visible_apps[:5])
            summary = (
                f"No allowlisted quick-launch apps detected; visible windows include: {top_names}."
            )
        else:
            summary = "No running desktop windows detected."

        return {
            "allowlisted": [
                {
                    "app_key": item.app_key,
                    "display_name": item.display_name,
                    "process_name": item.process_name,
                    "pid": item.pid,
                    "window_title": item.window_title,
                }
                for item in allowlisted_running
            ],
            "visible_windows": visible_apps,
            "message": summary,
        }

    def is_app_running(self, app_name: str) -> bool:
        """Return True if the allowlisted application currently has a running process or window."""
        entry = validate_allowed_app(app_name, self._allowed_apps)
        windows = self._enum_windows()
        if self._match_windows_for_entry(entry, windows):
            return True
        proc_names = _PROCESS_NAMES_BY_APP_KEY.get(entry.key, (entry.executable.lower(),))
        non_host = {name for name in proc_names if name != "applicationframehost.exe"}
        return any(name.lower() in non_host for name in self._enum_processes().values())

    def switch_app(self, app_name: str) -> dict[str, object]:
        """Bring a running allowlisted application window to the foreground."""
        entry = validate_allowed_app(app_name, self._allowed_apps)
        windows = self._match_windows_for_entry(entry, self._enum_windows())
        if not windows:
            raise AutomationError(f"{entry.display_name} does not have an open visible window.")

        target = windows[0]
        focused = self._focus_window(target.hwnd)
        if not focused:
            logger.warning(
                "SetForegroundWindow returned False for app=%s hwnd=%s", entry.key, target.hwnd
            )
            return {
                "app_key": entry.key,
                "display_name": entry.display_name,
                "hwnd": target.hwnd,
                "window_title": target.title,
                "focused": False,
                "message": (
                    f"Restored {entry.display_name} ({target.title}); Windows kept current focus."
                ),
            }

        return {
            "app_key": entry.key,
            "display_name": entry.display_name,
            "hwnd": target.hwnd,
            "window_title": target.title,
            "focused": True,
            "message": f"Switched to {entry.display_name} ({target.title}).",
        }

    def open_and_focus(
        self,
        app_name: str,
        *,
        wait_seconds: float = 3.0,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, object]:
        """Ensure an allowlisted app has a visible window and bring it to foreground."""
        entry = validate_allowed_app(app_name, self._allowed_apps)
        windows = self._match_windows_for_entry(entry, self._enum_windows())
        newly_launched = not bool(windows)
        if newly_launched:
            self.open_app(entry.key, cancel_event=cancel_event)
            deadline = time.monotonic() + max(0.2, wait_seconds)
            while not windows and time.monotonic() < deadline:
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError(f"Cancelled waiting for {entry.display_name} window.")
                time.sleep(0.05)
                windows = self._match_windows_for_entry(entry, self._enum_windows())

        if not windows:
            raise AutomationError(
                f"{entry.display_name} launched, but no visible window appeared in time."
            )

        res = self.switch_app(entry.key)
        # Allow newly spawned WinUI/XAML controls (e.g. Windows 11 Notepad) to finish mounting.
        settle = (
            (1.8 if newly_launched else 0.3)
            if self._spawn_process is default_spawn_process
            else 0.0
        )
        if settle > 0:
            time.sleep(settle)
        return res

    def close_app(self, app_name: str) -> dict[str, object]:
        """Request graceful close via WM_CLOSE without force-killing processes."""
        entry = validate_allowed_app(app_name, self._allowed_apps)
        windows = self._match_windows_for_entry(entry, self._enum_windows())
        if not windows:
            raise AutomationError(
                f"{entry.display_name} is not running with an open window to close."
            )

        closed_count = 0
        for win in windows:
            if self._close_window(win.hwnd):
                closed_count += 1

        if closed_count == 0:
            raise AutomationError(f"Could not deliver close request to {entry.display_name}.")

        logger.info("Sent WM_CLOSE to app=%s windows=%d", entry.key, closed_count)
        return {
            "app_key": entry.key,
            "display_name": entry.display_name,
            "windows_signaled": closed_count,
            "message": (
                f"Requested {entry.display_name} to close safely. "
                "If there is unsaved work, Windows will ask you before closing."
            ),
        }

    @staticmethod
    def _match_windows_for_entry(
        entry: AppAllowlistEntry,
        windows: Sequence[WindowHandleInfo],
    ) -> list[WindowHandleInfo]:
        """Match visible desktop windows belonging to an allowlisted app."""
        proc_names = _PROCESS_NAMES_BY_APP_KEY.get(entry.key, (entry.executable.lower(),))
        title_hints = _WINDOW_TITLE_HINTS_BY_APP_KEY.get(entry.key, ())
        matches: list[WindowHandleInfo] = []

        for win in windows:
            proc_lower = win.process_name.lower()
            title_lower = win.title.lower()
            if proc_lower == "applicationframehost.exe":
                if any(hint in title_lower for hint in title_hints):
                    matches.append(win)
                continue
            if proc_lower in proc_names:
                matches.append(win)
                continue
            if not proc_lower and title_hints and any(hint in title_lower for hint in title_hints):
                matches.append(win)
        return matches
