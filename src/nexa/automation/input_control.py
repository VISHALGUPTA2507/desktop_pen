"""Safe Windows keyboard input control using ctypes SendInput and pre-keystroke guards."""

from __future__ import annotations

import ctypes
import logging
import sys
import threading
import time
from collections.abc import Callable, Mapping
from ctypes import wintypes
from dataclasses import dataclass

import psutil

from nexa.automation.app_control import _PROCESS_NAMES_BY_APP_KEY
from nexa.core.config import AppAllowlistEntry
from nexa.core.exceptions import AutomationError, PermissionDeniedError, ValidationError
from nexa.security.validators import (
    validate_allowlisted_hotkey,
    validate_allowlisted_key,
    validate_approved_input_app,
    validate_mouse_coordinates,
    validate_safe_input_text,
)

logger = logging.getLogger(__name__)

_INPUT_MOUSE = 0
_INPUT_KEYBOARD = 1
_MOUSEEVENTF_MOVE = 0x0001
_MOUSEEVENTF_LEFTDOWN = 0x0002
_MOUSEEVENTF_LEFTUP = 0x0004
_MOUSEEVENTF_RIGHTDOWN = 0x0008
_MOUSEEVENTF_RIGHTUP = 0x0010
_MOUSEEVENTF_VIRTUALDESK = 0x4000
_MOUSEEVENTF_ABSOLUTE = 0x8000
_SM_XVIRTUALSCREEN = 76
_SM_YVIRTUALSCREEN = 77
_SM_CXVIRTUALSCREEN = 78
_SM_CYVIRTUALSCREEN = 79
_SM_CXSCREEN = 0
_SM_CYSCREEN = 1
_KEYEVENTF_EXTENDEDKEY = 0x0001
_KEYEVENTF_KEYUP = 0x0002
_KEYEVENTF_UNICODE = 0x0004
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_TOKEN_QUERY = 0x0008
_TOKEN_ELEVATION_CLASS = 20
_GWL_STYLE = -16
_ES_PASSWORD = 0x0020
_EM_GETPASSWORDCHAR = 0x00D2
_SMTO_ABORTIFHUNG = 0x0002
_DEFAULT_CHUNK_SIZE = 32

_SENSITIVE_WINDOW_PROCESSES = frozenset(
    {
        "consent.exe",
        "credentialuibroker.exe",
        "lockapp.exe",
        "logonui.exe",
        "lsass.exe",
        "taskmgr.exe",
    }
)
_SENSITIVE_WINDOW_TITLE_TERMS = (
    "password",
    "passphrase",
    "passcode",
    "sign in",
    "log in",
    "credential",
    "user account control",
    "windows security",
    "lock screen",
)

_VK_CONTROL = 0x11
_CF_UNICODETEXT = 13
_GMEM_MOVEABLE = 0x0002
_VK_BY_KEY: dict[str, tuple[int, bool]] = {
    "backspace": (0x08, False),
    "tab": (0x09, False),
    "enter": (0x0D, False),
    "escape": (0x1B, False),
    "space": (0x20, False),
    "page_up": (0x21, True),
    "page_down": (0x22, True),
    "end": (0x23, True),
    "home": (0x24, True),
    "left": (0x25, True),
    "up": (0x26, True),
    "right": (0x27, True),
    "down": (0x28, True),
    "delete": (0x2E, True),
}
_VK_BY_HOTKEY_CHAR: dict[str, int] = {
    "a": 0x41,
    "c": 0x43,
    "f": 0x46,
    "n": 0x4E,
    "s": 0x53,
    "v": 0x56,
    "x": 0x58,
    "y": 0x59,
    "z": 0x5A,
}

_ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", _MOUSEINPUT),
        ("ki", _KEYBDINPUT),
        ("hi", _HARDWAREINPUT),
    ]


class _INPUT(ctypes.Structure):
    _anonymous_ = ("ii",)
    _fields_ = [
        ("type", wintypes.DWORD),
        ("ii", _INPUT_UNION),
    ]


class _TOKEN_ELEVATION(ctypes.Structure):
    _fields_ = [("TokenIsElevated", wintypes.DWORD)]


class _GUITHREADINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("hwndActive", wintypes.HWND),
        ("hwndFocus", wintypes.HWND),
        ("hwndCapture", wintypes.HWND),
        ("hwndMenuOwner", wintypes.HWND),
        ("hwndMoveSize", wintypes.HWND),
        ("hwndCaret", wintypes.HWND),
        ("rcCaret", wintypes.RECT),
    ]


@dataclass(frozen=True, slots=True)
class ForegroundWindowInfo:
    """Verified runtime metadata for the currently focused Windows desktop window."""

    hwnd: int
    pid: int
    process_name: str
    title: str
    is_elevated: bool
    is_password_focused: bool
    elevation_error: str | None = None
    window_rect: tuple[int, int, int, int] = (0, 0, 0, 0)


def _read_process_name(pid: int) -> str:
    if pid <= 0:
        return ""
    try:
        return str(psutil.Process(pid).name() or "")
    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
        return ""


def _check_pid_elevated(pid: int) -> tuple[bool, str | None]:
    """Fail-closed elevation check via OpenProcessToken + GetTokenInformation."""
    if sys.platform != "win32" or pid <= 0:
        return True, "Unavailable Windows process handle."

    kernel32 = ctypes.windll.kernel32
    advapi32 = ctypes.windll.advapi32
    proc_handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not proc_handle:
        return True, "Process access denied or elevated (UIPI protected)."

    token_handle = wintypes.HANDLE()
    try:
        if not advapi32.OpenProcessToken(proc_handle, _TOKEN_QUERY, ctypes.byref(token_handle)):
            return True, "Unable to inspect process elevation token."
        elevation = _TOKEN_ELEVATION()
        ret_len = wintypes.DWORD(0)
        ok = advapi32.GetTokenInformation(
            token_handle,
            _TOKEN_ELEVATION_CLASS,
            ctypes.byref(elevation),
            ctypes.sizeof(elevation),
            ctypes.byref(ret_len),
        )
        if not ok:
            return True, "Failed querying process elevation state."
        return bool(elevation.TokenIsElevated), None
    finally:
        if token_handle:
            kernel32.CloseHandle(token_handle)
        kernel32.CloseHandle(proc_handle)


def _check_password_focus(tid: int, title: str, process_name: str) -> bool:
    """Detect Win32 password edit controls and sensitive login/security windows."""
    if process_name.lower() in _SENSITIVE_WINDOW_PROCESSES:
        return True
    title_lower = title.lower()
    if any(term in title_lower for term in _SENSITIVE_WINDOW_TITLE_TERMS):
        return True
    if sys.platform != "win32" or tid <= 0:
        return False

    user32 = ctypes.windll.user32
    gui = _GUITHREADINFO()
    gui.cbSize = ctypes.sizeof(_GUITHREADINFO)
    if not user32.GetGUIThreadInfo(tid, ctypes.byref(gui)):
        return False
    focus_hwnd = int(gui.hwndFocus or 0)
    if focus_hwnd <= 0:
        return False

    style = int(user32.GetWindowLongW(focus_hwnd, _GWL_STYLE))
    if style & _ES_PASSWORD:
        return True

    pw_char = _ULONG_PTR(0)
    sent = user32.SendMessageTimeoutW(
        focus_hwnd,
        _EM_GETPASSWORDCHAR,
        0,
        0,
        _SMTO_ABORTIFHUNG,
        100,
        ctypes.byref(pw_char),
    )
    return bool(sent and pw_char.value != 0)


def _read_window_rect(hwnd: int) -> tuple[int, int, int, int]:
    """Return Windows desktop bounding rectangle (left, top, right, bottom) for hwnd."""
    if sys.platform != "win32" or hwnd <= 0:
        return (0, 0, 0, 0)
    rect = wintypes.RECT()
    if not ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return (0, 0, 0, 0)
    return (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))


def default_get_screen_bounds() -> tuple[int, int, int, int]:
    """Return virtual desktop screen bounds (left, top, width, height) in pixels."""
    if sys.platform != "win32":
        return (0, 0, 1920, 1080)
    user32 = ctypes.windll.user32
    vleft = int(user32.GetSystemMetrics(_SM_XVIRTUALSCREEN))
    vtop = int(user32.GetSystemMetrics(_SM_YVIRTUALSCREEN))
    vwidth = int(user32.GetSystemMetrics(_SM_CXVIRTUALSCREEN))
    vheight = int(user32.GetSystemMetrics(_SM_CYVIRTUALSCREEN))
    if vwidth <= 0 or vheight <= 0:
        vleft = 0
        vtop = 0
        vwidth = int(user32.GetSystemMetrics(_SM_CXSCREEN))
        vheight = int(user32.GetSystemMetrics(_SM_CYSCREEN))
    return (vleft, vtop, max(0, vwidth), max(0, vheight))


def _pixel_to_absolute(x: int, y: int, bounds: tuple[int, int, int, int]) -> tuple[int, int]:
    vleft, vtop, vwidth, vheight = bounds
    abs_x = max(0, min(65535, int(((x - vleft) * 65535) // max(1, vwidth - 1))))
    abs_y = max(0, min(65535, int(((y - vtop) * 65535) // max(1, vheight - 1))))
    return abs_x, abs_y


def default_inspect_foreground_window() -> ForegroundWindowInfo:
    """Inspect the active Windows foreground window, process elevation, and focus state."""
    if sys.platform != "win32":
        return ForegroundWindowInfo(0, 0, "", "", is_elevated=False, is_password_focused=False)

    user32 = ctypes.windll.user32
    hwnd = int(user32.GetForegroundWindow())
    if hwnd <= 0:
        return ForegroundWindowInfo(0, 0, "", "", is_elevated=False, is_password_focused=False)

    pid_val = wintypes.DWORD(0)
    tid = int(user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid_val)))
    pid = int(pid_val.value)
    length = int(user32.GetWindowTextLengthW(hwnd))
    title = ""
    if length > 0:
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value.strip()

    proc_name = _read_process_name(pid)
    elevated, elev_err = _check_pid_elevated(pid)
    pw_focused = _check_password_focus(tid, title, proc_name)
    rect = _read_window_rect(hwnd)
    return ForegroundWindowInfo(
        hwnd=hwnd,
        pid=pid,
        process_name=proc_name,
        title=title,
        is_elevated=elevated,
        is_password_focused=pw_focused,
        elevation_error=elev_err,
        window_rect=rect,
    )


def _send_input_array(events: list[_INPUT]) -> int:
    if sys.platform != "win32":
        raise AutomationError("Windows SendInput is only supported on Windows.")
    if not events:
        return 0
    arr = (_INPUT * len(events))(*events)
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    sent = int(user32.SendInput(len(events), arr, ctypes.sizeof(_INPUT)))
    if sent != len(events):
        err_code = ctypes.get_last_error()
        detail = (
            f" (WinError {err_code}: {ctypes.FormatError(err_code).strip()})" if err_code else ""
        )
        raise AutomationError(
            f"Windows SendInput delivered {sent} of {len(events)} input events{detail}."
        )
    return sent


def default_send_mouse_click(
    x: int,
    y: int,
    button: str = "left",
    *,
    screen_bounds: tuple[int, int, int, int] | None = None,
) -> int:
    """Inject bounded move + mouse click sequence atomically via SendInput."""
    bounds = screen_bounds if screen_bounds is not None else default_get_screen_bounds()
    abs_x, abs_y = _pixel_to_absolute(x, y, bounds)
    abs_flags = _MOUSEEVENTF_ABSOLUTE | _MOUSEEVENTF_VIRTUALDESK

    events: list[_INPUT] = [
        _INPUT(
            type=_INPUT_MOUSE,
            mi=_MOUSEINPUT(
                dx=abs_x,
                dy=abs_y,
                mouseData=0,
                dwFlags=_MOUSEEVENTF_MOVE | abs_flags,
                time=0,
                dwExtraInfo=0,
            ),
        )
    ]

    def _add_click(down_flag: int, up_flag: int) -> None:
        events.append(
            _INPUT(
                type=_INPUT_MOUSE,
                mi=_MOUSEINPUT(
                    dx=abs_x,
                    dy=abs_y,
                    mouseData=0,
                    dwFlags=down_flag | abs_flags,
                    time=0,
                    dwExtraInfo=0,
                ),
            )
        )
        events.append(
            _INPUT(
                type=_INPUT_MOUSE,
                mi=_MOUSEINPUT(
                    dx=abs_x,
                    dy=abs_y,
                    mouseData=0,
                    dwFlags=up_flag | abs_flags,
                    time=0,
                    dwExtraInfo=0,
                ),
            )
        )

    if button == "left":
        _add_click(_MOUSEEVENTF_LEFTDOWN, _MOUSEEVENTF_LEFTUP)
    elif button == "right":
        _add_click(_MOUSEEVENTF_RIGHTDOWN, _MOUSEEVENTF_RIGHTUP)
    elif button == "double":
        _add_click(_MOUSEEVENTF_LEFTDOWN, _MOUSEEVENTF_LEFTUP)
        _add_click(_MOUSEEVENTF_LEFTDOWN, _MOUSEEVENTF_LEFTUP)
    else:
        raise ValidationError(f"Unsupported mouse button '{button}'.")

    return _send_input_array(events)


def default_send_unicode_text(text: str) -> int:
    """Inject a bounded plain-text chunk via SendInput KEYEVENTF_UNICODE."""
    events: list[_INPUT] = []
    utf16 = text.encode("utf-16-le")
    for idx in range(0, len(utf16), 2):
        code_unit = int.from_bytes(utf16[idx : idx + 2], "little")
        events.append(
            _INPUT(
                type=_INPUT_KEYBOARD,
                ki=_KEYBDINPUT(
                    wVk=0,
                    wScan=code_unit,
                    dwFlags=_KEYEVENTF_UNICODE,
                    time=0,
                    dwExtraInfo=0,
                ),
            )
        )
        events.append(
            _INPUT(
                type=_INPUT_KEYBOARD,
                ki=_KEYBDINPUT(
                    wVk=0,
                    wScan=code_unit,
                    dwFlags=_KEYEVENTF_UNICODE | _KEYEVENTF_KEYUP,
                    time=0,
                    dwExtraInfo=0,
                ),
            )
        )
    return _send_input_array(events)


def default_send_unicode_text_paced(
    text: str,
    *,
    char_delay_seconds: float = 0.008,
    key_hold_seconds: float = 0.003,
) -> int:
    """Send each UTF-16 unit with split KEYDOWN/KEYUP calls for WinUI/RichEdit accuracy."""
    total_events = 0
    utf16 = text.encode("utf-16-le")
    unit_count = len(utf16) // 2
    for unit_idx in range(unit_count):
        offset = unit_idx * 2
        code_unit = int.from_bytes(utf16[offset : offset + 2], "little")
        down_ev = _INPUT(
            type=_INPUT_KEYBOARD,
            ki=_KEYBDINPUT(
                wVk=0,
                wScan=code_unit,
                dwFlags=_KEYEVENTF_UNICODE,
                time=0,
                dwExtraInfo=0,
            ),
        )
        up_ev = _INPUT(
            type=_INPUT_KEYBOARD,
            ki=_KEYBDINPUT(
                wVk=0,
                wScan=code_unit,
                dwFlags=_KEYEVENTF_UNICODE | _KEYEVENTF_KEYUP,
                time=0,
                dwExtraInfo=0,
            ),
        )
        total_events += _send_input_array([down_ev])
        if key_hold_seconds > 0:
            time.sleep(key_hold_seconds)
        total_events += _send_input_array([up_ev])
        if char_delay_seconds > 0 and unit_idx + 1 < unit_count:
            time.sleep(char_delay_seconds)
    return total_events


def default_send_virtual_key(canonical_key: str) -> int:
    """Inject a single allowlisted virtual key press and release via SendInput."""
    spec = _VK_BY_KEY.get(canonical_key)
    if spec is None:
        raise PermissionDeniedError(f"Key '{canonical_key}' is not supported.")
    vk_code, extended = spec
    base_flag = _KEYEVENTF_EXTENDEDKEY if extended else 0
    events = [
        _INPUT(
            type=_INPUT_KEYBOARD,
            ki=_KEYBDINPUT(wVk=vk_code, wScan=0, dwFlags=base_flag, time=0, dwExtraInfo=0),
        ),
        _INPUT(
            type=_INPUT_KEYBOARD,
            ki=_KEYBDINPUT(
                wVk=vk_code,
                wScan=0,
                dwFlags=base_flag | _KEYEVENTF_KEYUP,
                time=0,
                dwExtraInfo=0,
            ),
        ),
    ]
    return _send_input_array(events)


def default_send_hotkey(canonical_hotkey: str) -> int:
    """Inject an allowlisted Ctrl+<key> editing shortcut atomically via SendInput."""
    parts = canonical_hotkey.split("+")
    if len(parts) != 2 or parts[0] != "ctrl" or parts[1] not in _VK_BY_HOTKEY_CHAR:
        raise PermissionDeniedError(f"Hotkey '{canonical_hotkey}' is blocked.")
    target_vk = _VK_BY_HOTKEY_CHAR[parts[1]]
    events = [
        _INPUT(
            type=_INPUT_KEYBOARD,
            ki=_KEYBDINPUT(wVk=_VK_CONTROL, wScan=0, dwFlags=0, time=0, dwExtraInfo=0),
        ),
        _INPUT(
            type=_INPUT_KEYBOARD,
            ki=_KEYBDINPUT(wVk=target_vk, wScan=0, dwFlags=0, time=0, dwExtraInfo=0),
        ),
        _INPUT(
            type=_INPUT_KEYBOARD,
            ki=_KEYBDINPUT(wVk=target_vk, wScan=0, dwFlags=_KEYEVENTF_KEYUP, time=0, dwExtraInfo=0),
        ),
        _INPUT(
            type=_INPUT_KEYBOARD,
            ki=_KEYBDINPUT(
                wVk=_VK_CONTROL, wScan=0, dwFlags=_KEYEVENTF_KEYUP, time=0, dwExtraInfo=0
            ),
        ),
    ]
    return _send_input_array(events)


def _clipboard_unicode_get() -> str | None:
    """Read CF_UNICODETEXT from the Windows clipboard safely."""
    if sys.platform != "win32":
        return None
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    user32.GetClipboardData.restype = ctypes.c_void_p
    kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
    if not user32.OpenClipboard(None):
        return None
    try:
        handle = user32.GetClipboardData(_CF_UNICODETEXT)
        if not handle:
            return None
        ptr = kernel32.GlobalLock(handle)
        if not ptr:
            return None
        try:
            return ctypes.wstring_at(ptr)
        finally:
            kernel32.GlobalUnlock(handle)
    finally:
        user32.CloseClipboard()


def _clipboard_unicode_set(text: str | None) -> None:
    """Replace or clear CF_UNICODETEXT on the Windows clipboard safely."""
    if sys.platform != "win32":
        return
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
    kernel32.GlobalAlloc.restype = ctypes.c_void_p
    kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
    user32.SetClipboardData.argtypes = [wintypes.UINT, ctypes.c_void_p]
    user32.SetClipboardData.restype = ctypes.c_void_p
    if not user32.OpenClipboard(None):
        return
    try:
        user32.EmptyClipboard()
        if not text:
            return
        encoded = (text + "\x00").encode("utf-16-le")
        handle = kernel32.GlobalAlloc(_GMEM_MOVEABLE, len(encoded))
        if not handle:
            return
        ptr = kernel32.GlobalLock(handle)
        if not ptr:
            return
        try:
            ctypes.memmove(ptr, encoded, len(encoded))
        finally:
            kernel32.GlobalUnlock(handle)
        user32.SetClipboardData(_CF_UNICODETEXT, handle)
    finally:
        user32.CloseClipboard()


def default_read_foreground_text() -> str:
    """Copy text from the verified foreground editor while preserving prior clipboard."""
    if sys.platform != "win32":
        raise AutomationError("Reading desktop editor text is supported on Windows only.")
    previous_clip = _clipboard_unicode_get()
    try:
        _clipboard_unicode_set(None)
        default_send_hotkey("ctrl+a")
        time.sleep(0.08)
        default_send_hotkey("ctrl+c")
        time.sleep(0.14)
        copied = _clipboard_unicode_get() or ""
        default_send_virtual_key("right")
        return copied
    finally:
        _clipboard_unicode_set(previous_clip)


class WindowsInputController:
    """Controlled Windows keyboard controller with strict foreground and Level 2 checks."""

    def __init__(
        self,
        allowed_apps: Mapping[str, AppAllowlistEntry],
        *,
        allowed_input_apps: tuple[str, ...] = ("notepad",),
        max_input_chars: int = 1000,
        foreground_inspector: Callable[[], ForegroundWindowInfo] = (
            default_inspect_foreground_window
        ),
        text_sender: Callable[[str], int] = default_send_unicode_text_paced,
        key_sender: Callable[[str], int] = default_send_virtual_key,
        hotkey_sender: Callable[[str], int] = default_send_hotkey,
        mouse_sender: Callable[[int, int, str], int] = default_send_mouse_click,
        text_reader: Callable[[], str] = default_read_foreground_text,
        screen_bounds_getter: Callable[[], tuple[int, int, int, int]] = default_get_screen_bounds,
        chunk_size: int = _DEFAULT_CHUNK_SIZE,
        chunk_delay_seconds: float = 0.0,
    ) -> None:
        self._allowed_apps = allowed_apps
        self._allowed_input_apps = allowed_input_apps
        self._max_input_chars = max_input_chars
        self._inspect_foreground = foreground_inspector
        self._send_text = text_sender
        self._send_key = key_sender
        self._send_hotkey = hotkey_sender
        self._send_mouse = mouse_sender
        self._read_text = text_reader
        self._get_screen_bounds = screen_bounds_getter
        self._chunk_size = max(1, min(64, int(chunk_size)))
        self._chunk_delay = max(0.0, float(chunk_delay_seconds))

    def type_text(
        self,
        text: str,
        *,
        app_name: str | None = None,
        user_confirmed: bool = False,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, object]:
        """Type bounded plain text into the verified foreground allowlisted window."""
        if not user_confirmed:
            raise PermissionDeniedError(
                "Explicit Level 2 user confirmation is required before typing text."
            )
        target_name = app_name or self._allowed_input_apps[0]
        entry = validate_approved_input_app(
            target_name, self._allowed_apps, self._allowed_input_apps
        )
        clean_text = validate_safe_input_text(text, max_length=self._max_input_chars)

        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Desktop typing cancelled.")
        initial = self._verify_foreground_target(entry)
        typed_chars = 0
        for idx in range(0, len(clean_text), self._chunk_size):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Desktop typing cancelled.")
            current = self._verify_foreground_target(entry)
            if current.hwnd != initial.hwnd:
                raise AutomationError(
                    f"Foreground window focus changed while typing into {entry.display_name}; "
                    "stopped immediately."
                )
            chunk = clean_text[idx : idx + self._chunk_size]
            self._send_text(chunk)
            typed_chars += len(chunk)
            if self._chunk_delay > 0 and idx + self._chunk_size < len(clean_text):
                if cancel_event is not None:
                    if cancel_event.wait(timeout=self._chunk_delay):
                        raise InterruptedError("Desktop typing cancelled.")
                else:
                    time.sleep(self._chunk_delay)

        logger.info("Typed %d characters into approved app=%s", typed_chars, entry.key)
        return {
            "app_key": entry.key,
            "display_name": entry.display_name,
            "chars_typed": typed_chars,
            "window_title": initial.title,
            "message": f"Typed {typed_chars} characters into {entry.display_name}.",
        }

    def press_key(
        self,
        key: str,
        *,
        app_name: str | None = None,
        repeat: int = 1,
        user_confirmed: bool = False,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, object]:
        """Press a single allowlisted editing/navigation key into the verified target app."""
        if not user_confirmed:
            raise PermissionDeniedError(
                "Explicit Level 2 user confirmation is required before pressing keys."
            )
        if isinstance(repeat, bool) or not isinstance(repeat, int) or repeat < 1 or repeat > 10:
            raise ValidationError("Key repeat count must be an integer between 1 and 10.")
        target_name = app_name or self._allowed_input_apps[0]
        entry = validate_approved_input_app(
            target_name, self._allowed_apps, self._allowed_input_apps
        )
        canonical_key = validate_allowlisted_key(key)

        initial = self._verify_foreground_target(entry)
        for _ in range(repeat):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Desktop key press cancelled.")
            current = self._verify_foreground_target(entry)
            if current.hwnd != initial.hwnd:
                raise AutomationError(
                    f"Foreground window focus changed during key press in {entry.display_name}."
                )
            self._send_key(canonical_key)

        logger.info("Pressed key=%s repeat=%d in app=%s", canonical_key, repeat, entry.key)
        return {
            "app_key": entry.key,
            "display_name": entry.display_name,
            "key": canonical_key,
            "repeat": repeat,
            "message": f"Pressed '{canonical_key}' ({repeat}x) in {entry.display_name}.",
        }

    def send_hotkey(
        self,
        keys: str,
        *,
        app_name: str | None = None,
        user_confirmed: bool = False,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, object]:
        """Send an allowlisted shortcut into the verified active allowlisted window."""
        if not user_confirmed:
            raise PermissionDeniedError(
                "Explicit Level 2 user confirmation is required before sending shortcuts."
            )
        target_name = app_name or self._allowed_input_apps[0]
        entry = validate_approved_input_app(
            target_name, self._allowed_apps, self._allowed_input_apps
        )
        canonical_combo = validate_allowlisted_hotkey(keys)

        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Desktop shortcut cancelled.")
        self._verify_foreground_target(entry)
        self._send_hotkey(canonical_combo)

        logger.info("Sent shortcut=%s in app=%s", canonical_combo, entry.key)
        return {
            "app_key": entry.key,
            "display_name": entry.display_name,
            "keys": canonical_combo,
            "message": f"Sent shortcut '{canonical_combo}' in {entry.display_name}.",
        }

    def click_mouse(
        self,
        x: object,
        y: object,
        *,
        app_name: str | None = None,
        button: str = "left",
        user_confirmed: bool = False,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, object]:
        """Click validated coordinates strictly inside the verified foreground target window."""
        if not user_confirmed:
            raise PermissionDeniedError(
                "Explicit Level 2 user confirmation is required before clicking with the mouse."
            )
        target_name = app_name or self._allowed_input_apps[0]
        entry = validate_approved_input_app(
            target_name, self._allowed_apps, self._allowed_input_apps
        )
        x_val, y_val, clean_btn = validate_mouse_coordinates(x, y, button=button)

        vleft, vtop, vwidth, vheight = self._get_screen_bounds()
        if (
            vwidth <= 0
            or vheight <= 0
            or not (vleft <= x_val < vleft + vwidth and vtop <= y_val < vtop + vheight)
        ):
            raise PermissionDeniedError(
                f"Click coordinates ({x_val}, {y_val}) are outside active desktop screen bounds."
            )

        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Desktop mouse click cancelled.")

        initial = self._verify_foreground_target(entry)
        self._verify_point_inside_window(x_val, y_val, initial, entry)

        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Desktop mouse click cancelled.")
        current = self._verify_foreground_target(entry)
        if current.hwnd != initial.hwnd:
            raise AutomationError(
                f"Foreground window focus changed before clicking {entry.display_name}; aborted."
            )
        self._verify_point_inside_window(x_val, y_val, current, entry)

        self._send_mouse(x_val, y_val, clean_btn)
        logger.info(
            "Clicked (%d, %d) button=%s inside approved app=%s",
            x_val,
            y_val,
            clean_btn,
            entry.key,
        )
        return {
            "app_key": entry.key,
            "display_name": entry.display_name,
            "x": x_val,
            "y": y_val,
            "button": clean_btn,
            "window_title": current.title,
            "message": f"Clicked ({x_val}, {y_val}) [{clean_btn}] in {entry.display_name}.",
        }

    def read_text(
        self,
        *,
        app_name: str | None = None,
        user_confirmed: bool = False,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, object]:
        """Read text inside the verified foreground approved application window."""
        if not user_confirmed:
            raise PermissionDeniedError(
                "Explicit Level 2 user confirmation is required before reading Notepad text."
            )
        target_name = app_name or self._allowed_input_apps[0]
        entry = validate_approved_input_app(
            target_name, self._allowed_apps, self._allowed_input_apps
        )
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Desktop text read cancelled.")

        fg = self._verify_foreground_target(entry)
        raw = self._read_text()
        content = raw.replace("\r\n", "\n").rstrip("\n")
        logger.info("Read %d characters from approved app=%s", len(content), entry.key)
        msg = (
            f"{entry.display_name} content:\n{content}"
            if content
            else f"{entry.display_name} is currently empty."
        )
        return {
            "app_key": entry.key,
            "display_name": entry.display_name,
            "chars_read": len(content),
            "content": content,
            "window_title": fg.title,
            "message": msg,
        }

    def clear_text(
        self,
        *,
        app_name: str | None = None,
        user_confirmed: bool = False,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, object]:
        """Clear text inside the verified foreground approved application window."""
        if not user_confirmed:
            raise PermissionDeniedError(
                "Explicit Level 2 user confirmation is required before clearing Notepad text."
            )
        target_name = app_name or self._allowed_input_apps[0]
        entry = validate_approved_input_app(
            target_name, self._allowed_apps, self._allowed_input_apps
        )
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Desktop text clear cancelled.")

        fg = self._verify_foreground_target(entry)
        self._send_hotkey("ctrl+a")
        if self._send_hotkey is default_send_hotkey:
            time.sleep(0.05)
        self._send_key("backspace")
        logger.info("Cleared text inside approved app=%s", entry.key)
        return {
            "app_key": entry.key,
            "display_name": entry.display_name,
            "cleared": True,
            "window_title": fg.title,
            "message": f"Cleared text inside {entry.display_name}.",
        }

    @staticmethod
    def _verify_point_inside_window(
        x_val: int,
        y_val: int,
        info: ForegroundWindowInfo,
        entry: AppAllowlistEntry,
    ) -> None:
        left, top, right, bottom = info.window_rect
        if right <= left or bottom <= top:
            raise AutomationError(
                f"Unable to verify visible window boundaries for {entry.display_name}."
            )
        if not (left <= x_val < right and top <= y_val < bottom):
            raise PermissionDeniedError(
                f"Click coordinates ({x_val}, {y_val}) are outside {entry.display_name} "
                f"window boundaries ({left}, {top}, {right}, {bottom})."
            )

    def _verify_foreground_target(self, entry: AppAllowlistEntry) -> ForegroundWindowInfo:
        """Enforce non-elevated, non-password, matching allowlisted foreground window."""
        info = self._inspect_foreground()
        if info.hwnd <= 0:
            raise AutomationError(
                f"No active desktop window is focused. Open and focus {entry.display_name} first."
            )
        if info.is_elevated:
            detail = f" ({info.elevation_error})" if info.elevation_error else ""
            raise PermissionDeniedError(
                f"Blocked desktop input into elevated or protected window{detail}."
            )
        if info.is_password_focused:
            raise PermissionDeniedError(
                "Blocked desktop input because a password or security prompt is focused."
            )

        proc_lower = info.process_name.strip().lower()
        expected_procs = _PROCESS_NAMES_BY_APP_KEY.get(entry.key, (entry.executable.lower(),))

        if not proc_lower:
            raise PermissionDeniedError(
                f"Unable to verify foreground process name for {entry.display_name}; "
                "desktop input blocked."
            )
        if proc_lower not in expected_procs:
            raise PermissionDeniedError(
                f"Active window is '{info.process_name}', not approved target {entry.display_name}."
            )
        return info
