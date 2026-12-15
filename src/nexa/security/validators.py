"""Security validators for local endpoints, URLs, apps, and filesystem paths."""

from __future__ import annotations

import ipaddress
import logging
import os
import re
import socket
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlparse

from nexa.core.exceptions import PermissionDeniedError, ValidationError

if TYPE_CHECKING:
    from nexa.core.config import AppAllowlistEntry

_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_METADATA_HOSTS = frozenset(
    {
        "metadata",
        "metadata.google.internal",
        "metadata.goog",
        "instance-data",
        "169.254.169.254",
        "fd00:ec2::254",
    }
)
_BLOCKED_HOST_SUFFIXES = (".localhost", ".local", ".internal", ".arpa", ".home", ".lan")
_CGNAT_NETWORK = ipaddress.IPv4Network("100.64.0.0/10")
_SHELL_META_CHARS = frozenset({"&", "|", ";", ">", "<", "`", "$", "\n", "\r"})
_LOGGER = logging.getLogger(__name__)
_DEFAULT_MAX_MEMORY_CHARS = 300
_DEFAULT_MAX_INPUT_CHARS = 1000
_MAX_DESKTOP_X = 7680
_MAX_DESKTOP_Y = 4320
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_INPUT_DISALLOWED_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_SHELL_COMMAND_TOKENS = ("&&", "||", ";", "|", "`", "$(", "\n", "\r")
_ALLOWED_KEY_ALIASES: dict[str, str] = {
    "enter": "enter",
    "return": "enter",
    "tab": "tab",
    "escape": "escape",
    "esc": "escape",
    "backspace": "backspace",
    "delete": "delete",
    "del": "delete",
    "space": "space",
    "up": "up",
    "down": "down",
    "left": "left",
    "right": "right",
    "home": "home",
    "end": "end",
    "page_up": "page_up",
    "pgup": "page_up",
    "page_down": "page_down",
    "pgdn": "page_down",
}
ALLOWED_INPUT_KEYS: frozenset[str] = frozenset(_ALLOWED_KEY_ALIASES.values())
ALLOWED_INPUT_HOTKEYS: frozenset[str] = frozenset(
    {
        "ctrl+a",
        "ctrl+c",
        "ctrl+v",
        "ctrl+x",
        "ctrl+z",
        "ctrl+y",
        "ctrl+s",
        "ctrl+f",
        "ctrl+n",
    }
)
ALLOWED_MOUSE_BUTTONS: frozenset[str] = frozenset({"left", "right", "double"})
SUPPORTED_CHAT_EXPORT_EXTENSIONS: frozenset[str] = frozenset({".md", ".txt"})
_EXPORT_INVALID_NAME_CHARS = frozenset('<>:"|?*\x00')
_OLLAMA_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,119}$")
_SENSITIVE_MEMORY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "private_key",
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----|"
            r"\b(?:ssh-rsa|ssh-ed25519|ecdsa-sha2-nistp256)\s+[A-Za-z0-9+/=]{16,}",
            re.IGNORECASE,
        ),
    ),
    (
        "api_key_or_token",
        re.compile(
            r"\b(?:sk-(?:proj-)?[A-Za-z0-9_-]{16,}|AIza[0-9A-Za-z_-]{20,}|gh[pou]_[A-Za-z0-9]{20,}|"
            r"github_pat_[A-Za-z0-9_]{20,}|xox[baprs]-[A-Za-z0-9-]{10,}|AKIA[0-9A-Z]{16}|"
            r"eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,})\b|"
            r"\bBearer\s+[A-Za-z0-9._-]{16,}|"
            r"\b(?:api[_\s-]*key|access[_\s-]*token|refresh[_\s-]*token|secret[_\s-]*key|"
            r"client[_\s-]*secret|auth[_\s-]*token|private[_\s-]*key)\b(?:\s*(?:is|=|:)\s*|\s+)\S{4,}",
            re.IGNORECASE,
        ),
    ),
    (
        "password_or_pin",
        re.compile(
            r"\b(?:password|passcode|passphrase|pwd|pin(?:\s*code|\s*number)?|atm\s*pin|"
            r"upi\s*pin|wi-?fi\s*password)\b(?:\s*(?:is|=|:)\s*|\s+)\S{2,}",
            re.IGNORECASE,
        ),
    ),
    (
        "otp_code",
        re.compile(
            r"\b(?:otp|one[-\s]*time\s*password|(?:verification|2fa|mfa)\s*code)\b"
            r"(?:\s*(?:is|=|:)\s*|\s+)[0-9A-Za-z-]{4,12}\b",
            re.IGNORECASE,
        ),
    ),
    (
        "payment_card_or_cvv",
        re.compile(
            r"\b(?:cvv|cvc|card\s*number|(?:credit|debit)\s*card(?:\s*number)?)\b"
            r"(?:\s*(?:is|=|:)\s*|\s+)[\d -]{3,23}",
            re.IGNORECASE,
        ),
    ),
)
_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")


def default_protected_directories() -> tuple[Path, ...]:
    """Return protected OS and sensitive user credential directories."""
    home = Path.home().resolve()
    candidates = [
        Path("C:/Windows"),
        Path("C:/Program Files"),
        Path("C:/Program Files (x86)"),
        Path("C:/ProgramData"),
        home / ".ssh",
        home / ".aws",
        home / ".gnupg",
        home / ".azure",
        home / "AppData" / "Roaming",
        home / "AppData" / "Local" / "Microsoft" / "Credentials",
        home / "AppData" / "Local" / "Microsoft" / "Vault",
        home / "AppData" / "Local" / "Packages",
        home / "AppData" / "Local" / "Google" / "Chrome" / "User Data",
        home / "AppData" / "Local" / "Microsoft" / "Edge" / "User Data",
    ]
    return tuple(p.resolve() for p in candidates)


def validate_local_endpoint(url: str) -> str:
    """Validate that an AI endpoint targets localhost/127.0.0.1 only."""
    cleaned = url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"}:
        raise ValidationError(f"Unsupported endpoint scheme: '{parsed.scheme}'.")
    host = (parsed.hostname or "").lower()
    if host not in _LOCAL_HOSTS:
        raise ValidationError(
            f"External host '{host}' is blocked. Phase 1 allows local endpoints only."
        )
    return cleaned


def validate_public_ip(ip_text: str) -> str:
    """Validate that a resolved IPv4/IPv6 address is strictly globally routable."""
    cleaned = ip_text.split("%", 1)[0].strip()
    try:
        ip_obj = ipaddress.ip_address(cleaned)
    except ValueError as exc:
        raise ValidationError(f"Invalid IP address '{ip_text}'.") from exc

    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped

    if (
        ip_obj.is_loopback
        or ip_obj.is_private
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
        or (isinstance(ip_obj, ipaddress.IPv4Address) and ip_obj in _CGNAT_NETWORK)
        or not ip_obj.is_global
    ):
        raise PermissionDeniedError(
            f"Blocked non-public destination IP '{ip_obj}' (SSRF protection)."
        )
    return str(ip_obj)


def resolve_and_validate_public_ips(
    hostname: str,
    port: int,
    *,
    resolver: Callable[..., list[tuple[object, ...]]] | None = None,
) -> list[str]:
    """Resolve hostname via DNS and require every returned IP to be public."""
    lookup = resolver or socket.getaddrinfo
    try:
        records = lookup(hostname, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ValidationError(f"Could not resolve hostname '{hostname}': {exc}") from exc

    validated_ips: list[str] = []
    seen: set[str] = set()
    for record in records:
        sockaddr = record[4] if len(record) >= 5 else None
        if not isinstance(sockaddr, tuple) or not sockaddr:
            continue
        raw_ip = str(sockaddr[0])
        checked_ip = validate_public_ip(raw_ip)
        if checked_ip not in seen:
            seen.add(checked_ip)
            validated_ips.append(checked_ip)

    if not validated_ips:
        raise ValidationError(f"Hostname '{hostname}' did not resolve to any valid IP address.")
    return validated_ips


def validate_public_https_url(
    url: str,
    *,
    resolve_dns: bool = False,
    resolver: Callable[..., list[tuple[object, ...]]] | None = None,
) -> str:
    """Validate an external public HTTPS URL against SSRF, local hosts, and non-public IPs."""
    cleaned = url.strip()
    if not cleaned or any(ch in cleaned for ch in ("\x00", "\r", "\n", "\\")):
        raise ValidationError("URL contains forbidden control or backslash characters.")

    parsed = urlparse(cleaned)
    if parsed.scheme.lower() != "https":
        raise ValidationError(
            f"Blocked URL scheme '{parsed.scheme}'. Only secure 'https://' URLs are allowed."
        )
    if not parsed.netloc or not parsed.hostname:
        raise ValidationError("URL must include a valid hostname.")
    if parsed.username or parsed.password:
        raise ValidationError("URLs containing embedded credentials are not allowed.")

    host = parsed.hostname.rstrip(".").lower()
    if host in _LOCAL_HOSTS or host in _METADATA_HOSTS:
        raise PermissionDeniedError(f"Blocked internal or metadata host '{host}'.")
    if any(host.endswith(suffix) for suffix in _BLOCKED_HOST_SUFFIXES):
        raise PermissionDeniedError(f"Blocked internal hostname '{host}'.")

    # Reject IP literals targeting loopback/private/link-local/reserved/multicast ranges.
    try:
        ipaddress.ip_address(host)
        validate_public_ip(host)
    except ValueError:
        # Plain single-label internal hostnames (e.g. 'intranet') are rejected.
        if "." not in host:
            raise ValidationError(f"Hostname '{host}' must be a public domain name.") from None

    if resolve_dns:
        port = parsed.port or 443
        resolve_and_validate_public_ips(host, port, resolver=resolver)

    return cleaned


def validate_external_https_url(url: str) -> str:
    """Validate an external browser URL (strictly HTTPS, no credentials or private IPs)."""
    try:
        return validate_public_https_url(url, resolve_dns=False)
    except PermissionDeniedError as exc:
        raise ValidationError(str(exc)) from exc


def validate_safe_path(target: Path, allowed_root: Path) -> Path:
    """Resolve a path and ensure it stays within an allowed root directory."""
    resolved_root = allowed_root.resolve()
    resolved_target = target.resolve()
    if not resolved_target.is_relative_to(resolved_root):
        raise ValidationError(f"Path '{resolved_target}' escapes allowed root '{resolved_root}'.")
    return resolved_target


def resolve_user_path_candidate(raw_path: str, approved_roots: Sequence[Path]) -> Path:
    """Resolve friendly user-folder prefixes only when that root is approved."""
    cleaned = raw_path.strip().strip("\"'")
    candidate = Path(cleaned).expanduser()
    if candidate.is_absolute() or not cleaned:
        return candidate

    resolved_roots = {r.expanduser().resolve() for r in approved_roots}
    parts = candidate.parts
    if parts:
        first = parts[0].lower()
        for folder_name in ("desktop", "documents", "downloads", "pictures"):
            if first == folder_name:
                home_root = (Path.home() / folder_name.capitalize()).resolve()
                if home_root in resolved_roots:
                    return home_root.joinpath(*parts[1:])
                named_root = next(
                    (root for root in resolved_roots if root.name.lower() == folder_name),
                    None,
                )
                if named_root is not None:
                    return named_root.joinpath(*parts[1:])
    return candidate


def _check_symlink_chain(
    expanded: Path,
    resolved_roots: tuple[Path, ...],
    resolved_protected: tuple[Path, ...],
) -> None:
    """Reject any symbolic-link or junction pointing outside approved roots."""
    candidates = (expanded, *expanded.parents)
    for node in candidates:
        try:
            is_link = node.is_symlink()
        except OSError:
            continue
        if not is_link:
            continue
        try:
            link_target = Path(os.readlink(node))
            if not link_target.is_absolute():
                link_target = node.parent / link_target
            link_resolved = link_target.resolve()
        except OSError as exc:
            raise PermissionDeniedError(
                f"Unable to safely resolve symbolic link '{node}'."
            ) from exc

        for blocked in resolved_protected:
            if link_resolved == blocked or link_resolved.is_relative_to(blocked):
                raise PermissionDeniedError(
                    f"Symbolic link '{node}' targets protected directory '{blocked}'."
                )
        if not any(
            link_resolved == root or link_resolved.is_relative_to(root) for root in resolved_roots
        ):
            raise PermissionDeniedError(
                f"Symbolic-link escape '{node}' -> '{link_resolved}' outside approved roots."
            )


def validate_approved_filesystem_path(
    target: Path,
    approved_roots: Sequence[Path],
    *,
    protected_dirs: Sequence[Path] | None = None,
) -> Path:
    """Validate that a filesystem path is inside approved roots and never protected."""
    raw_str = str(target)
    if "\x00" in raw_str:
        raise ValidationError("Invalid null byte in path.")

    expanded = target.expanduser()
    resolved = expanded.resolve()
    protected = protected_dirs if protected_dirs is not None else default_protected_directories()
    resolved_protected = tuple(p.expanduser().resolve() for p in protected)
    resolved_roots = tuple(r.expanduser().resolve() for r in approved_roots)

    _check_symlink_chain(expanded, resolved_roots, resolved_protected)

    for blocked in resolved_protected:
        if resolved == blocked or resolved.is_relative_to(blocked):
            raise PermissionDeniedError(f"Access to protected directory '{blocked}' is denied.")

    for root in resolved_roots:
        if resolved == root or resolved.is_relative_to(root):
            return resolved

    raise ValidationError(f"Path '{resolved}' is outside approved user directories.")


def validate_allowed_app(
    app_query: str,
    allowlist: Mapping[str, AppAllowlistEntry],
) -> AppAllowlistEntry:
    """Resolve a requested app name strictly against the configured allowlist."""
    cleaned = app_query.strip().lower()
    if not cleaned:
        raise ValidationError("Application name cannot be empty.")
    if any(ch in _SHELL_META_CHARS for ch in cleaned):
        raise PermissionDeniedError("Shell metacharacters are forbidden in application names.")

    for key, entry in allowlist.items():
        if cleaned == key.lower() or cleaned in {a.lower() for a in entry.aliases}:
            return entry

    raise PermissionDeniedError(f"Application '{app_query}' is not on the approved allowlist.")


def reject_shell_command(command_text: str) -> None:
    """Unconditionally block arbitrary shell or PowerShell execution requests."""
    _LOGGER.warning(
        "Blocked arbitrary shell/PowerShell execution request (length=%d)",
        len(command_text) if isinstance(command_text, str) else 0,
    )
    raise PermissionDeniedError("Arbitrary shell/PowerShell execution is blocked by policy.")


def _passes_luhn(digits: str) -> bool:
    """Return True when a 13–19 digit numeric string satisfies the Luhn checksum."""
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        num = int(ch)
        if idx % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


def _reject_sensitive_text(sanitized: str, *, context_label: str) -> None:
    """Reject secrets, passwords, PINs, OTPs, API keys, private keys, and payment cards."""
    for rule_name, pattern in _SENSITIVE_MEMORY_PATTERNS:
        if pattern.search(sanitized):
            _LOGGER.warning("Rejected %s matching rule: %s", context_label, rule_name)
            raise PermissionDeniedError(
                "Sensitive secrets, passwords, PINs, OTPs, payment cards, API keys, "
                f"and tokens cannot be used in {context_label}."
            )

    for match in _CARD_CANDIDATE_RE.finditer(sanitized):
        digits = "".join(ch for ch in match.group(0) if ch.isdigit())
        if _passes_luhn(digits):
            _LOGGER.warning("Rejected %s matching rule: payment_card_luhn", context_label)
            raise PermissionDeniedError(
                f"Sensitive payment card numbers cannot be used in {context_label}."
            )


def reject_sensitive_content(text: str, *, context_label: str) -> None:
    """Public validator rejecting credentials, keys, PINs, OTPs, and card numbers."""
    collapsed = " ".join(_CONTROL_CHARS_RE.sub(" ", text).split())
    if collapsed:
        _reject_sensitive_text(collapsed, context_label=context_label)


_URL_QUERY_RE = re.compile(r"(https?://[^\s?#]+)\?[^\s#]*")


def sanitize_audit_text(text: str | None, *, max_length: int = 200) -> str:
    """Redact credentials, tokens, URL queries, and control chars for audit logs."""
    if text is None:
        return ""
    cleaned = " ".join(_CONTROL_CHARS_RE.sub(" ", str(text)).replace("\n", " ").split())
    if not cleaned:
        return ""
    cleaned = _URL_QUERY_RE.sub(r"\1?[REDACTED_QUERY]", cleaned)
    for _rule_name, pattern in _SENSITIVE_MEMORY_PATTERNS:
        cleaned = pattern.sub("[REDACTED]", cleaned)
    cleaned = _CARD_CANDIDATE_RE.sub(
        lambda m: (
            "[REDACTED]"
            if _passes_luhn("".join(ch for ch in m.group(0) if ch.isdigit()))
            else m.group(0)
        ),
        cleaned,
    )
    if len(cleaned) > max_length:
        return cleaned[: max(1, max_length - 3)].rstrip() + "..."
    return cleaned


def validate_safe_memory_content(
    content: str,
    *,
    max_length: int = _DEFAULT_MAX_MEMORY_CHARS,
) -> str:
    """Validate and sanitize persistent memory text, rejecting credentials and secrets."""
    if not isinstance(content, str) or "\x00" in content:
        _LOGGER.warning("Rejected memory content matching rule: invalid_input")
        raise ValidationError("Memory content must be valid text without null bytes.")

    stripped_controls = _CONTROL_CHARS_RE.sub("", content)
    sanitized = " ".join(stripped_controls.split())
    if not sanitized:
        raise ValidationError("Memory content cannot be empty.")

    if len(sanitized) > max_length:
        _LOGGER.warning("Rejected memory content exceeding max length (%d)", max_length)
        raise ValidationError(f"Memory content exceeds maximum length of {max_length} characters.")

    _reject_sensitive_text(sanitized, context_label="persistent memory")
    return sanitized


def validate_approved_input_app(
    app_query: str,
    allowlist: Mapping[str, AppAllowlistEntry],
    allowed_input_apps: Sequence[str],
) -> AppAllowlistEntry:
    """Resolve app_query via allowlist and enforce desktop-input target approval."""
    entry = validate_allowed_app(app_query, allowlist)
    approved_keys = {item.strip().lower() for item in allowed_input_apps if item.strip()}
    if entry.key.lower() not in approved_keys:
        raise PermissionDeniedError(
            f"Desktop keyboard/mouse input into '{entry.display_name}' is not approved."
        )
    return entry


def validate_safe_input_text(
    text: str,
    *,
    max_length: int = _DEFAULT_MAX_INPUT_CHARS,
) -> str:
    """Validate bounded plain text for desktop typing without control chars, shells, or secrets."""
    if not isinstance(text, str) or "\x00" in text:
        raise ValidationError("Input text must be a valid string without null bytes.")
    if any(token in text for token in _SHELL_COMMAND_TOKENS):
        raise PermissionDeniedError(
            "Control newlines and shell command chaining tokens are forbidden in desktop input."
        )
    if _INPUT_DISALLOWED_CONTROL_RE.search(text):
        raise ValidationError("ASCII control characters are not permitted in desktop input text.")
    cleaned = text.strip()
    if not cleaned:
        raise ValidationError("Input text cannot be empty.")
    if len(cleaned) > max_length:
        raise ValidationError(f"Input text exceeds maximum length of {max_length} characters.")
    _reject_sensitive_text(cleaned, context_label="desktop input")
    return cleaned


def validate_allowlisted_key(key: str) -> str:
    """Validate a single non-destructive navigation or editing key against the allowlist."""
    if not isinstance(key, str) or not key.strip():
        raise ValidationError("Key name must be a non-empty string.")
    raw = key.strip().lower()
    if any(ch in _SHELL_META_CHARS for ch in raw) or _INPUT_DISALLOWED_CONTROL_RE.search(raw):
        raise PermissionDeniedError("Invalid characters in key specification.")
    canonical = _ALLOWED_KEY_ALIASES.get(raw)
    if canonical is None:
        raise PermissionDeniedError(f"Key '{key}' is not on the approved input key allowlist.")
    return canonical


def validate_allowlisted_hotkey(keys: str) -> str:
    """Validate a safe editing hotkey combo strictly against ALLOWED_INPUT_HOTKEYS."""
    if not isinstance(keys, str) or not keys.strip():
        raise ValidationError("Hotkey specification must be a non-empty string.")
    raw = keys.strip().lower()
    if any(ch in _SHELL_META_CHARS for ch in raw) or _INPUT_DISALLOWED_CONTROL_RE.search(raw):
        raise PermissionDeniedError("Invalid characters in hotkey specification.")
    parts = [part.strip() for part in raw.split("+") if part.strip()]
    if len(parts) < 2:
        raise PermissionDeniedError(f"Hotkey '{keys}' is not on the approved shortcut allowlist.")
    normalized_parts = ["ctrl" if part == "control" else part for part in parts]
    combo = "+".join(normalized_parts)
    if combo not in ALLOWED_INPUT_HOTKEYS:
        raise PermissionDeniedError(
            f"Shortcut '{keys}' is blocked; only safe editing shortcuts are permitted."
        )
    return combo


def validate_mouse_coordinates(
    x: object,
    y: object,
    *,
    button: str = "left",
    max_x: int = _MAX_DESKTOP_X,
    max_y: int = _MAX_DESKTOP_Y,
) -> tuple[int, int, str]:
    """Validate integer screen coordinates and mouse click button."""
    if isinstance(x, bool) or not isinstance(x, int):
        raise ValidationError("Mouse coordinate 'x' must be an integer.")
    if isinstance(y, bool) or not isinstance(y, int):
        raise ValidationError("Mouse coordinate 'y' must be an integer.")
    if x < 0 or x > max_x or y < 0 or y > max_y:
        raise ValidationError(
            f"Mouse coordinates ({x}, {y}) are outside permitted bounds (0..{max_x}, 0..{max_y})."
        )
    if not isinstance(button, str) or not button.strip():
        raise ValidationError("Mouse button must be 'left', 'right', or 'double'.")
    clean_btn = button.strip().lower()
    if clean_btn not in ALLOWED_MOUSE_BUTTONS:
        raise ValidationError(
            f"Unsupported mouse button '{button}'. Must be 'left', 'right', or 'double'."
        )
    return x, y, clean_btn


def validate_export_file_path(
    raw_path: str,
    approved_roots: Sequence[Path],
    *,
    requested_format: str | None = None,
) -> tuple[Path, str]:
    """Validate an approved .md or .txt chat-export destination path."""
    if not isinstance(raw_path, str) or "\x00" in raw_path or _CONTROL_CHARS_RE.search(raw_path):
        raise ValidationError("Export path must be valid text without control characters.")
    cleaned = raw_path.strip().strip("\"'")
    if not cleaned:
        raise ValidationError("Export destination path cannot be empty.")

    candidate = resolve_user_path_candidate(cleaned, approved_roots)
    resolved = validate_approved_filesystem_path(candidate, approved_roots)

    leaf = resolved.name
    if not leaf or leaf in {".", ".."} or any(ch in _EXPORT_INVALID_NAME_CHARS for ch in leaf):
        raise ValidationError("Export filename must be a plain valid filename.")

    ext = resolved.suffix.lower()
    if ext not in SUPPORTED_CHAT_EXPORT_EXTENSIONS:
        raise ValidationError(
            f"Unsupported export extension '{ext or '(none)'}'. Only .md and .txt are allowed."
        )

    fmt_ext = ext.lstrip(".")
    if requested_format is not None:
        clean_fmt = str(requested_format).strip().lower().lstrip(".")
        fmt_aliases = {"md": "md", "markdown": "md", "txt": "txt", "text": "txt"}
        normalized_fmt = fmt_aliases.get(clean_fmt)
        if normalized_fmt is None:
            raise ValidationError(
                f"Unsupported export format '{requested_format}'. Use 'md' or 'txt'."
            )
        if normalized_fmt != fmt_ext:
            raise ValidationError(
                f"Export format '{normalized_fmt}' does not match file extension '{ext}'."
            )
        fmt_ext = normalized_fmt

    return resolved, fmt_ext


def validate_ollama_model_name(model_name: object) -> str:
    """Validate a local Ollama model identifier without URLs, traversal, or control chars."""
    if not isinstance(model_name, str):
        raise ValidationError("Ollama model name must be a string.")
    cleaned = model_name.strip()
    if (
        not cleaned
        or "://" in cleaned
        or ".." in cleaned
        or "//" in cleaned
        or cleaned.startswith(("/", "\\", "-"))
        or any(ch in _SHELL_META_CHARS for ch in cleaned)
        or _CONTROL_CHARS_RE.search(cleaned)
        or not _OLLAMA_MODEL_NAME_RE.fullmatch(cleaned)
    ):
        raise ValidationError(f"Invalid Ollama model identifier '{model_name}'.")
    return cleaned
