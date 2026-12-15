"""Safe Windows system monitoring, volume, screenshot, and workstation lock service."""

from __future__ import annotations

import ctypes
import logging
import re
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import psutil

from nexa.core.exceptions import ActionValidationError, AutomationError
from nexa.security.validators import validate_safe_path

logger = logging.getLogger(__name__)

_DRIVE_RE = re.compile(r"^([A-Za-z]):?(?:\\|/)?$")
_BYTES_PER_GB = 1024**3


def _default_set_windows_volume(level: int) -> int:
    """Set master speaker volume scalar via Windows Core Audio (pycaw + comtypes)."""
    if sys.platform != "win32":
        raise AutomationError("Volume control is supported on Windows only.")
    try:
        import comtypes  # type: ignore[import-untyped]
        from pycaw.pycaw import AudioUtilities  # type: ignore[import-untyped]
    except ImportError as exc:
        raise AutomationError("Audio volume library (pycaw) is unavailable.") from exc

    co_initialized = False
    try:
        comtypes.CoInitialize()
        co_initialized = True
        speakers = AudioUtilities.GetSpeakers()
        if speakers is None:
            raise AutomationError("No active speaker output device was found.")
        endpoint = getattr(speakers, "EndpointVolume", None)
        if endpoint is None:
            raise AutomationError("Audio output device does not expose EndpointVolume.")
        endpoint.SetMasterVolumeLevelScalar(level / 100.0, None)
        resulting = round(float(endpoint.GetMasterVolumeLevelScalar()) * 100)
        return max(0, min(100, resulting))
    except AutomationError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise AutomationError(f"Failed to adjust Windows speaker volume: {exc}") from exc
    finally:
        if co_initialized:
            comtypes.CoUninitialize()


def _default_lock_workstation() -> bool:
    """Lock the Windows desktop via user32.LockWorkStation."""
    if sys.platform != "win32":
        raise AutomationError("Workstation locking is supported on Windows only.")
    user32 = ctypes.windll.user32
    return bool(user32.LockWorkStation())


def _default_netsh_wlan() -> tuple[int, str, str]:
    """Query Wi-Fi state via netsh wlan show interfaces with shell=False."""
    if sys.platform != "win32":
        return 1, "", "Non-Windows platform"
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    completed = subprocess.run(
        ["netsh", "wlan", "show", "interfaces"],
        shell=False,
        capture_output=True,
        text=True,
        timeout=5,
        creationflags=creationflags,
    )
    return completed.returncode, completed.stdout or "", completed.stderr or ""


def _parse_netsh_wlan_output(output: str) -> dict[str, str]:
    """Extract clean key-value fields from netsh wlan show interfaces stdout."""
    fields: dict[str, str] = {}
    for line in output.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        clean_key = " ".join(key.strip().lower().split())
        clean_val = value.strip()
        if clean_key and clean_key not in fields:
            fields[clean_key] = clean_val
    return fields


class WindowsSystemService:
    """Read-only system telemetry and confirmation-gated system controls."""

    def __init__(
        self,
        screenshots_dir: Path,
        *,
        cpu_percent_fn: Callable[[float], float] | None = None,
        virtual_memory_fn: Callable[[], object] | None = None,
        disk_usage_fn: Callable[[str], object] | None = None,
        battery_fn: Callable[[], object | None] | None = None,
        wlan_query_fn: Callable[[], tuple[int, str, str]] = _default_netsh_wlan,
        net_stats_fn: Callable[[], dict[str, object]] | None = None,
        volume_setter_fn: Callable[[int], int] = _default_set_windows_volume,
        screenshot_saver_fn: Callable[[Path], Path] | None = None,
        workstation_locker_fn: Callable[[], bool] = _default_lock_workstation,
    ) -> None:
        self._screenshots_dir = screenshots_dir.expanduser().resolve()
        self._cpu_percent = cpu_percent_fn or (
            lambda interval: psutil.cpu_percent(interval=interval)
        )
        self._virtual_memory = virtual_memory_fn or psutil.virtual_memory
        self._disk_usage = disk_usage_fn or psutil.disk_usage
        self._battery = battery_fn or psutil.sensors_battery
        self._wlan_query = wlan_query_fn
        self._net_stats = net_stats_fn or psutil.net_if_stats
        self._volume_setter = volume_setter_fn
        self._screenshot_saver = screenshot_saver_fn
        self._workstation_locker = workstation_locker_fn

    def set_screenshot_saver(self, saver: Callable[[Path], Path]) -> None:
        """Attach a GUI-thread screenshot capture callback after initialization."""
        self._screenshot_saver = saver

    def get_system_stats(self, metric: str = "all") -> dict[str, object]:
        """Read current CPU percentage, RAM percentage, total RAM, and available RAM."""
        norm_metric = (metric or "all").strip().lower()
        if norm_metric not in {"cpu", "ram", "all"}:
            raise ActionValidationError("Metric must be 'cpu', 'ram', or 'all'.")

        cpu_pct = round(float(self._cpu_percent(0.2)), 1)
        mem = self._virtual_memory()
        total_gb = round(float(mem.total) / _BYTES_PER_GB, 2)  # type: ignore[attr-defined]
        avail_gb = round(float(mem.available) / _BYTES_PER_GB, 2)  # type: ignore[attr-defined]
        used_gb = round(max(0.0, total_gb - avail_gb), 2)
        ram_pct = round(float(mem.percent), 1)  # type: ignore[attr-defined]

        if norm_metric == "cpu":
            msg = f"CPU usage is currently {cpu_pct}%."
        elif norm_metric == "ram":
            msg = (
                f"RAM usage is {ram_pct}% ({used_gb} GB used, "
                f"{avail_gb} GB available of {total_gb} GB total)."
            )
        else:
            msg = (
                f"CPU usage is {cpu_pct}%. RAM usage is {ram_pct}% "
                f"({avail_gb} GB available of {total_gb} GB total)."
            )

        return {
            "metric": norm_metric,
            "cpu_percent": cpu_pct,
            "ram_percent": ram_pct,
            "ram_used_gb": used_gb,
            "ram_available_gb": avail_gb,
            "ram_total_gb": total_gb,
            "message": msg,
        }

    def get_disk_space(self, drive: str | None = None) -> dict[str, object]:
        """Read free, used, and total disk space for a validated drive root."""
        if drive:
            match = _DRIVE_RE.match(drive.strip())
            if not match:
                raise ActionValidationError("Drive must be a single drive letter such as 'C:'.")
            target_root = f"{match.group(1).upper()}:\\"
        else:
            home_drive = Path.home().drive or "C:"
            target_root = f"{home_drive}\\"

        try:
            usage = self._disk_usage(target_root)
        except OSError as exc:
            raise AutomationError(f"Drive '{target_root}' is unavailable: {exc}") from exc

        total_gb = round(float(usage.total) / _BYTES_PER_GB, 2)  # type: ignore[attr-defined]
        used_gb = round(float(usage.used) / _BYTES_PER_GB, 2)  # type: ignore[attr-defined]
        free_gb = round(float(usage.free) / _BYTES_PER_GB, 2)  # type: ignore[attr-defined]
        percent = round(float(usage.percent), 1)  # type: ignore[attr-defined]

        msg = f"Drive {target_root} has {free_gb} GB free of {total_gb} GB total ({percent}% used)."
        return {
            "drive": target_root,
            "total_gb": total_gb,
            "used_gb": used_gb,
            "free_gb": free_gb,
            "percent_used": percent,
            "message": msg,
        }

    def get_battery_status(self) -> dict[str, object]:
        """Read battery charge percentage and AC power connection state."""
        battery = self._battery()
        if battery is None:
            return {
                "present": False,
                "percent": None,
                "power_plugged": None,
                "message": "No battery sensor detected on this PC.",
            }

        percent = round(float(battery.percent), 1)  # type: ignore[attr-defined]
        plugged = bool(battery.power_plugged)  # type: ignore[attr-defined]
        secs_left = int(getattr(battery, "secsleft", -1) or -1)
        state_text = "plugged in / charging" if plugged else "on battery power"

        extra = ""
        if not plugged and secs_left > 0 and secs_left < 86_400 * 7:
            mins = secs_left // 60
            hrs, rem_mins = divmod(mins, 60)
            extra = f" (~{hrs}h {rem_mins}m remaining)" if hrs else f" (~{rem_mins}m remaining)"

        return {
            "present": True,
            "percent": percent,
            "power_plugged": plugged,
            "secs_left": secs_left,
            "message": f"Battery is at {percent}%, {state_text}{extra}.",
        }

    def get_wifi_status(self) -> dict[str, object]:
        """Check local Wi-Fi connection status without shell execution."""
        try:
            code, stdout, stderr = self._wlan_query()
        except (OSError, subprocess.SubprocessError) as exc:
            raise AutomationError(f"Failed to query Wi-Fi status: {exc}") from exc

        if code == 0 and stdout.strip():
            fields = _parse_netsh_wlan_output(stdout)
            state = fields.get("state", "").lower()
            ssid = fields.get("ssid", "")
            signal = fields.get("signal", "")
            radio = fields.get("radio status", "")

            if "connected" in state and "disconnected" not in state:
                parts = [f"Wi-Fi is connected to '{ssid or 'Unknown network'}'"]
                if signal:
                    parts.append(f"signal {signal}")
                msg = ", ".join(parts) + "."
                return {
                    "connected": True,
                    "ssid": ssid,
                    "signal": signal,
                    "state": state,
                    "message": msg,
                }
            if radio and "off" in radio.lower():
                return {
                    "connected": False,
                    "ssid": "",
                    "signal": "",
                    "state": "radio_off",
                    "message": "Wi-Fi radio is turned off.",
                }
            return {
                "connected": False,
                "ssid": ssid,
                "signal": signal,
                "state": state or "disconnected",
                "message": "Wi-Fi is currently disconnected.",
            }

        # Fallback check for systems without an active WLAN AutoConfig adapter
        stats = self._net_stats()
        wifi_up = any(
            ("wi-fi" in name.lower() or "wlan" in name.lower()) and getattr(info, "isup", False)
            for name, info in stats.items()
        )
        if wifi_up:
            return {
                "connected": True,
                "ssid": "",
                "signal": "",
                "state": "up",
                "message": "A Wi-Fi network interface is up.",
            }
        detail = stderr.strip() or stdout.strip() or "No connected Wi-Fi adapter detected."
        return {
            "connected": False,
            "ssid": "",
            "signal": "",
            "state": "unavailable",
            "message": f"Wi-Fi unavailable or disconnected ({detail}).",
        }

    def set_volume(self, level: int) -> dict[str, object]:
        """Validate level 0-100 and set master Windows speaker volume."""
        if isinstance(level, bool) or not isinstance(level, int) or level < 0 or level > 100:
            raise ActionValidationError("Volume level must be an integer between 0 and 100.")
        resulting = self._volume_setter(level)
        logger.info("Set Windows speaker volume requested=%d resulting=%d", level, resulting)
        return {
            "requested_level": level,
            "resulting_level": resulting,
            "message": f"System volume set to {resulting}%.",
        }

    def take_screenshot(self, filename: str | None = None) -> dict[str, object]:
        """Validate screenshot target inside screenshots_dir and capture desktop image."""
        if self._screenshot_saver is None:
            raise AutomationError("Desktop screenshot capture backend is unavailable.")

        if filename:
            cleaned = filename.strip()
            if not cleaned or any(sep in cleaned for sep in ("/", "\\", "..", ":")):
                raise ActionValidationError(
                    "Screenshot filename must be a plain name without path separators."
                )
            if not cleaned.lower().endswith(".png"):
                cleaned = f"{cleaned}.png"
        else:
            stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
            cleaned = f"nexa_screenshot_{stamp}.png"

        self._screenshots_dir.mkdir(parents=True, exist_ok=True)
        target_path = validate_safe_path(self._screenshots_dir / cleaned, self._screenshots_dir)
        saved_path = self._screenshot_saver(target_path)
        logger.info("Saved confirmed desktop screenshot to %s", saved_path)
        return {
            "path": str(saved_path),
            "filename": saved_path.name,
            "message": f"Screenshot saved to {saved_path}.",
        }

    def lock_computer(self) -> dict[str, object]:
        """Lock the Windows workstation after explicit confirmation."""
        ok = self._workstation_locker()
        if not ok:
            raise AutomationError("Windows LockWorkStation request failed.")
        logger.info("Executed confirmed Windows workstation lock")
        return {
            "locked": True,
            "message": "Computer workstation locked.",
        }
