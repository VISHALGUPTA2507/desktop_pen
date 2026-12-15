"""Safe read-only Windows desktop application discovery via Start Menu and Registry."""

from __future__ import annotations

import logging
import os
import re
import struct
import sys
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from nexa.core.config import AppAllowlistEntry
from nexa.core.exceptions import PermissionDeniedError, ValidationError
from nexa.security.validators import validate_allowed_app

logger = logging.getLogger(__name__)

_SHELL_META_CHARS = frozenset({"&", "|", ";", "`", "$", "<", ">", "\n", "\r", "\x00"})

BLOCKED_DISCOVERY_EXES: frozenset[str] = frozenset(
    {
        "cmd.exe",
        "powershell.exe",
        "pwsh.exe",
        "wscript.exe",
        "cscript.exe",
        "mshta.exe",
        "regedit.exe",
        "rundll32.exe",
        "msiexec.exe",
        "schtasks.exe",
        "diskpart.exe",
        "format.com",
        "net.exe",
        "net1.exe",
        "sc.exe",
        "bcdedit.exe",
        "control.exe",
    }
)

_SKIP_SHORTCUT_TERMS = ("uninstall", "uninstaller", "setup", "installer", "updater", "readme")

_CATEGORY_ALIASES: dict[str, tuple[str, ...]] = {
    "browser": ("chrome", "msedge", "edge", "firefox", "brave", "opera"),
    "music": ("spotify", "wmplayer", "windows media player", "vlc", "foobar2000", "itunes"),
    "editor": ("notepad", "vscode", "visual studio code", "notepad++"),
}

_KNOWN_WINDOWS_APPS: tuple[tuple[str, str, str, str, tuple[str, ...]], ...] = (
    ("paint", "Paint", "mspaint.exe", "utility", ("paint", "ms paint", "mspaint")),
    (
        "taskmgr",
        "Task Manager",
        "taskmgr.exe",
        "system",
        ("task manager", "taskmgr"),
    ),
    (
        "snippingtool",
        "Snipping Tool",
        "snippingtool.exe",
        "utility",
        ("snipping tool", "snipping"),
    ),
    (
        "msedge",
        "Microsoft Edge",
        "msedge.exe",
        "browser",
        ("edge", "microsoft edge", "msedge"),
    ),
    (
        "winword",
        "Microsoft Word",
        "winword.exe",
        "productivity",
        ("word", "microsoft word", "ms word", "winword"),
    ),
    (
        "excel",
        "Microsoft Excel",
        "excel.exe",
        "productivity",
        ("excel", "microsoft excel", "ms excel"),
    ),
    (
        "powerpnt",
        "Microsoft PowerPoint",
        "powerpnt.exe",
        "productivity",
        ("powerpoint", "microsoft powerpoint", "powerpnt"),
    ),
    (
        "wmplayer",
        "Windows Media Player",
        "wmplayer.exe",
        "media",
        ("windows media player", "media player", "wmplayer"),
    ),
    ("vlc", "VLC Media Player", "vlc.exe", "media", ("vlc", "vlc media player")),
    ("spotify", "Spotify", "spotify.exe", "media", ("spotify",)),
    ("firefox", "Mozilla Firefox", "firefox.exe", "browser", ("firefox", "mozilla firefox")),
)


def _normalize_key(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return slug[:64] or "app"


def parse_lnk_target(lnk_path: Path) -> Path | None:
    """Safely extract local target path from a Windows .lnk Shell Link file without COM/shell."""
    try:
        data = lnk_path.read_bytes()
    except OSError:
        return None
    if len(data) < 76:
        return None
    header_size, clsid = struct.unpack_from("<I16s", data, 0)
    if (
        header_size != 0x4C
        or clsid != b"\x01\x14\x02\x00\x00\x00\x00\x00\xc0\x00\x00\x00\x00\x00\x00F"
    ):
        return None

    flags = struct.unpack_from("<I", data, 20)[0]
    offset = 76

    # Skip LinkTargetIDList if present (flag bit 0)
    if flags & 0x01:
        if offset + 2 > len(data):
            return None
        id_list_size = struct.unpack_from("<H", data, offset)[0]
        offset += 2 + id_list_size

    # Parse LinkInfo if present (flag bit 1)
    if not (flags & 0x02) or offset + 28 > len(data):
        return None
    link_info_size, link_info_header_size, link_info_flags = struct.unpack_from(
        "<III", data, offset
    )
    if link_info_size < 28 or offset + link_info_size > len(data):
        return None
    if not (link_info_flags & 0x01):  # VolumeIDAndLocalBasePath
        return None

    local_base_offset = struct.unpack_from("<I", data, offset + 16)[0]
    if link_info_header_size >= 36 and offset + 32 <= len(data):
        unicode_offset = struct.unpack_from("<I", data, offset + 28)[0]
        if unicode_offset:
            start = offset + unicode_offset
            raw = data[start : offset + link_info_size]
            end = raw.find(b"\x00\x00")
            if end != -1 and end % 2 == 1:
                end = raw.find(b"\x00\x00", end + 1)
            text = raw[:end].decode("utf-16-le", errors="ignore") if end != -1 else ""
            if text:
                return Path(text)

    if local_base_offset:
        start = offset + local_base_offset
        raw = data[start : offset + link_info_size]
        end = raw.find(b"\x00")
        text = raw[:end].decode("mbcs", errors="ignore") if end != -1 else ""
        if text:
            return Path(text)
    return None


@dataclass(frozen=True, slots=True)
class DiscoveredApp:
    """Verified Windows desktop application metadata in NEXA's runtime catalogue."""

    app_key: str
    display_name: str
    executable_path: Path | None
    category: str
    source: str
    available: bool
    aliases: tuple[str, ...]
    process_names: tuple[str, ...]
    launch_args: tuple[str, ...] = ()

    def to_allowlist_entry(self) -> AppAllowlistEntry:
        """Convert this discovered app into a launchable AppAllowlistEntry."""
        target = str(self.executable_path) if self.executable_path is not None else self.app_key
        return AppAllowlistEntry(
            key=self.app_key,
            display_name=self.display_name,
            aliases=self.aliases or (self.app_key, self.display_name.lower()),
            executable=target,
            args=self.launch_args,
        )


def _read_registry_app_paths() -> dict[str, Path]:
    """Read safe HKLM/HKCU Windows App Paths entries without running external commands."""
    results: dict[str, Path] = {}
    if sys.platform != "win32":
        return results
    try:
        import winreg
    except ImportError:
        return results

    subkey_path = r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths"
    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        try:
            with winreg.OpenKey(hive, subkey_path) as root_key:
                idx = 0
                while idx < 500:
                    try:
                        exe_name = winreg.EnumKey(root_key, idx)
                        idx += 1
                    except OSError:
                        break
                    exe_lower = exe_name.lower()
                    if not exe_lower.endswith(".exe") or exe_lower in BLOCKED_DISCOVERY_EXES:
                        continue
                    try:
                        with winreg.OpenKey(root_key, exe_name) as app_key:
                            val, _ = winreg.QueryValueEx(app_key, "")
                    except OSError:
                        continue
                    if not isinstance(val, str) or not val.strip():
                        continue
                    expanded = Path(os.path.expandvars(val.strip().strip("\"'")))
                    if expanded.suffix.lower() == ".exe" and expanded.is_file():
                        results.setdefault(exe_lower, expanded)
        except OSError:
            continue
    return results


def _default_https_browser_key() -> str | None:
    """Detect user's configured default HTTPS browser key on Windows via Registry."""
    if sys.platform != "win32":
        return None
    try:
        import winreg

        path = r"SOFTWARE\Microsoft\Windows\Shell\Associations\UrlAssociations\https\UserChoice"
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, path) as key:
            prog_id, _ = winreg.QueryValueEx(key, "ProgId")
        low = str(prog_id or "").lower()
        if "chrome" in low:
            return "chrome"
        if "msedge" in low or "edge" in low:
            return "msedge"
        if "firefox" in low:
            return "firefox"
    except OSError:
        return None
    return None


def _default_start_menu_dirs() -> list[tuple[str, Path]]:
    dirs: list[tuple[str, Path]] = []
    appdata = os.environ.get("APPDATA")
    progdata = os.environ.get("PROGRAMDATA")
    if appdata:
        dirs.append(("start_menu_user", Path(appdata) / "Microsoft/Windows/Start Menu/Programs"))
    if progdata:
        dirs.append(("start_menu_common", Path(progdata) / "Microsoft/Windows/Start Menu/Programs"))
    return dirs


_DISCOVERY_LOCK = threading.Lock()
_SYSTEM_DISCOVERY_CACHE: dict[str, DiscoveredApp] | None = None


class AppDiscoveryService:
    """Read-only Windows application catalogue builder and safe query resolver."""

    def __init__(
        self,
        core_allowed_apps: Mapping[str, AppAllowlistEntry],
        *,
        start_menu_dirs: list[tuple[str, Path]] | None = None,
        registry_paths_fn=None,
        core_exe_resolver=None,
    ) -> None:
        self._core = dict(core_allowed_apps)
        self._start_menu_dirs = start_menu_dirs
        self._registry_paths_fn = registry_paths_fn
        self._core_exe_resolver = core_exe_resolver
        self._cache: dict[str, DiscoveredApp] | None = None

    def discover(self, *, refresh: bool = False) -> dict[str, DiscoveredApp]:
        """Return validated discovered applications indexed by canonical app_key."""
        global _SYSTEM_DISCOVERY_CACHE
        if self._cache is not None and not refresh:
            return dict(self._cache)

        is_default_system_scan = self._start_menu_dirs is None and self._registry_paths_fn is None
        if is_default_system_scan and not refresh:
            with _DISCOVERY_LOCK:
                if _SYSTEM_DISCOVERY_CACHE is not None:
                    self._cache = dict(_SYSTEM_DISCOVERY_CACHE)
                    return dict(_SYSTEM_DISCOVERY_CACHE)

        catalogue: dict[str, DiscoveredApp] = {}
        reg_paths: dict[str, Path] = (
            self._registry_paths_fn()
            if self._registry_paths_fn is not None
            else _read_registry_app_paths()
        )
        windir = Path(os.environ.get("WINDIR", "C:/Windows"))
        system32 = windir / "System32"

        # 1. Seed core NEXA allowlisted apps
        for key, entry in self._core.items():
            resolved: Path | None = (
                self._core_exe_resolver(entry) if self._core_exe_resolver is not None else None
            )
            if resolved is None:
                reg_hit = reg_paths.get(entry.executable.lower())
                if reg_hit is not None:
                    resolved = reg_hit
            cat = (
                "browser"
                if key == "chrome"
                else ("editor" if key in {"notepad", "vscode"} else "utility")
            )
            proc_name = resolved.name.lower() if resolved is not None else entry.executable.lower()
            catalogue[key] = DiscoveredApp(
                app_key=key,
                display_name=entry.display_name,
                executable_path=resolved,
                category=cat,
                source="core",
                available=resolved is not None,
                aliases=entry.aliases,
                process_names=(proc_name,),
                launch_args=entry.args,
            )

        # 2. Check known safe Windows / Office / Media executables
        for key, disp, exe_name, category, aliases in _KNOWN_WINDOWS_APPS:
            if key in catalogue:
                continue
            target = reg_paths.get(exe_name.lower())
            if target is None and (system32 / exe_name).is_file():
                target = system32 / exe_name
            if target is not None and exe_name.lower() not in BLOCKED_DISCOVERY_EXES:
                catalogue[key] = DiscoveredApp(
                    app_key=key,
                    display_name=disp,
                    executable_path=target,
                    category=category,
                    source="registry_app_paths"
                    if exe_name.lower() in reg_paths
                    else "windows_system",
                    available=True,
                    aliases=aliases,
                    process_names=(target.name.lower(), exe_name.lower()),
                )

        # 3. Scan Windows Start Menu .lnk shortcuts safely (local .exe targets only)
        menu_dirs = (
            self._start_menu_dirs
            if self._start_menu_dirs is not None
            else _default_start_menu_dirs()
        )
        for source_name, root in menu_dirs:
            if not root.exists() or not root.is_dir():
                continue
            for lnk in root.rglob("*.lnk"):
                disp_name = lnk.stem.strip()
                low_name = disp_name.lower()
                if not disp_name or any(skip in low_name for skip in _SKIP_SHORTCUT_TERMS):
                    continue
                target = parse_lnk_target(lnk)
                if target is None:
                    continue
                exe_lower = target.name.lower()
                if (
                    target.suffix.lower() != ".exe"
                    or exe_lower in BLOCKED_DISCOVERY_EXES
                    or not target.is_file()
                ):
                    continue
                norm_key = _normalize_key(disp_name)
                # Avoid overwriting an already-known canonical app pointing to same exe
                if any(
                    existing.executable_path is not None
                    and existing.executable_path.resolve() == target.resolve()
                    for existing in catalogue.values()
                ):
                    continue
                if norm_key in catalogue:
                    continue
                category = _infer_category(low_name, exe_lower)
                catalogue[norm_key] = DiscoveredApp(
                    app_key=norm_key,
                    display_name=disp_name,
                    executable_path=target.resolve(),
                    category=category,
                    source=source_name,
                    available=True,
                    aliases=(norm_key, low_name),
                    process_names=(exe_lower,),
                )

        self._cache = catalogue
        if is_default_system_scan:
            with _DISCOVERY_LOCK:
                _SYSTEM_DISCOVERY_CACHE = dict(catalogue)
        return dict(catalogue)

    def resolve_query(
        self,
        raw_query: str,
        *,
        refresh: bool = False,
    ) -> tuple[DiscoveredApp | None, list[DiscoveredApp]]:
        """Resolve an app name or generic role safely. Returns (exact_or_unique, ambiguous_list)."""
        cleaned = raw_query.strip()
        if not cleaned:
            raise ValidationError("Application name cannot be empty.")
        if any(ch in _SHELL_META_CHARS for ch in cleaned):
            raise PermissionDeniedError("Shell metacharacters are forbidden in application names.")

        low = re.sub(r"^(?:my|the)\s+", "", cleaned.lower()).strip()
        if (
            low in {exe.removesuffix(".exe") for exe in BLOCKED_DISCOVERY_EXES}
            or low in BLOCKED_DISCOVERY_EXES
        ):
            raise PermissionDeniedError(f"Application '{raw_query}' is restricted by policy.")

        # 1. Exact core allowlist check first
        try:
            core_entry = validate_allowed_app(low, self._core)
            cat = self.discover(refresh=refresh)
            matched = cat.get(core_entry.key)
            if matched is not None:
                return matched, []
        except PermissionDeniedError:
            pass

        cat = self.discover(refresh=refresh)

        # 2. Generic category requests ("my browser", "music player")
        if low in {"browser", "web browser", "internet browser"}:
            default_key = _default_https_browser_key()
            browsers = [app for app in cat.values() if app.category == "browser" and app.available]
            if default_key and default_key in cat and cat[default_key].available:
                return cat[default_key], []
            if len(browsers) == 1:
                return browsers[0], []
            if len(browsers) > 1:
                return None, browsers
            return None, []

        if low in {"music player", "media player", "audio player"}:
            players = [app for app in cat.values() if app.category == "media" and app.available]
            if len(players) == 1:
                return players[0], []
            if len(players) > 1:
                return None, players
            return None, []

        # 3. Exact key / alias / display_name match in discovered catalogue
        exact_hits = [
            app
            for app in cat.values()
            if low == app.app_key.lower()
            or low == app.display_name.lower()
            or low in {a.lower() for a in app.aliases}
        ]
        avail_exact = [a for a in exact_hits if a.available]
        if len(avail_exact) == 1:
            return avail_exact[0], []
        if len(avail_exact) > 1:
            return None, avail_exact
        if len(exact_hits) == 1:
            return exact_hits[0], []

        # 4. Safe word-boundary / prefix partial match on available discovered apps
        partial_hits = [
            app
            for app in cat.values()
            if app.available
            and (low in app.display_name.lower() or any(low in a.lower() for a in app.aliases))
        ]
        if len(partial_hits) == 1:
            return partial_hits[0], []
        if len(partial_hits) > 1:
            return None, partial_hits[:6]

        return None, []


def _infer_category(low_name: str, exe_lower: str) -> str:
    for cat, keywords in _CATEGORY_ALIASES.items():
        if any(k in low_name or k in exe_lower for k in keywords):
            return cat
    return "other"
