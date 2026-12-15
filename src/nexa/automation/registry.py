"""Central action schema registry for NEXA Phase 4 automation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from nexa.automation.models import ActionTier
from nexa.automation.policy import ACTION_TIERS, ALWAYS_BLOCKED_ACTIONS
from nexa.core.exceptions import ActionValidationError


class ArgType(StrEnum):
    """Supported primitive argument types for validated automation actions."""

    STR = "str"
    INT = "int"
    FLOAT = "float"
    BOOL = "bool"


@dataclass(frozen=True, slots=True)
class ToolArgumentSpec:
    """Schema specification for a single tool argument."""

    name: str
    arg_type: ArgType
    required: bool = True
    description: str = ""


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """Registered metadata, schema, security tier, and execution limits for an action."""

    name: str
    description: str
    arguments: tuple[ToolArgumentSpec, ...]
    tier: ActionTier
    requires_confirmation: bool
    timeout_seconds: float = 20.0
    enabled: bool = True
    target_arg: str | None = None

    @property
    def required_args(self) -> tuple[str, ...]:
        """Return names of required arguments in declaration order."""
        return tuple(arg.name for arg in self.arguments if arg.required)

    @property
    def optional_args(self) -> tuple[str, ...]:
        """Return names of optional arguments in declaration order."""
        return tuple(arg.name for arg in self.arguments if not arg.required)

    @property
    def arg_types(self) -> dict[str, ArgType]:
        """Return mapping of argument names to expected primitive types."""
        return {arg.name: arg.arg_type for arg in self.arguments}


def _check_arg_type(name: str, value: Any, expected: ArgType) -> Any:
    """Validate strict primitive type without implicit bool/int coercion."""
    if expected is ArgType.STR:
        if not isinstance(value, str):
            raise ActionValidationError(f"Argument '{name}' must be a string.")
        cleaned = value.strip()
        if not cleaned:
            raise ActionValidationError(f"Argument '{name}' cannot be empty.")
        return cleaned

    if expected is ArgType.INT:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ActionValidationError(f"Argument '{name}' must be an integer.")
        return value

    if expected is ArgType.FLOAT:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ActionValidationError(f"Argument '{name}' must be a number.")
        return float(value)

    if expected is ArgType.BOOL:
        if not isinstance(value, bool):
            raise ActionValidationError(f"Argument '{name}' must be a boolean.")
        return value

    raise ActionValidationError(f"Unsupported argument type '{expected}'.")


class ToolRegistry:
    """Central registry controlling which actions can be proposed and validated."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        """Register or replace an action specification."""
        policy_tier = ACTION_TIERS.get(spec.name)
        if policy_tier is not None and spec.tier != policy_tier:
            raise ActionValidationError(
                f"Tool '{spec.name}' tier '{spec.tier}' conflicts with policy '{policy_tier}'."
            )
        if spec.name in ALWAYS_BLOCKED_ACTIONS and spec.enabled:
            raise ActionValidationError(f"Blocked action '{spec.name}' cannot be enabled.")
        self._tools[spec.name] = spec

    def get(self, action_name: str) -> ToolSpec | None:
        """Return the ToolSpec for an action name if registered."""
        return self._tools.get(action_name)

    def require(self, action_name: str) -> ToolSpec:
        """Return the ToolSpec for a registered action or raise ActionValidationError."""
        spec = self._tools.get(action_name)
        if spec is None:
            raise ActionValidationError(f"Unknown automation action '{action_name}'.")
        return spec

    def is_registered(self, action_name: str) -> bool:
        """Return True when action_name exists in the registry."""
        return action_name in self._tools

    def is_enabled(self, action_name: str) -> bool:
        """Return True when action_name exists and is currently enabled."""
        spec = self._tools.get(action_name)
        return bool(spec and spec.enabled)

    def set_enabled(self, action_name: str, enabled: bool) -> None:
        """Toggle enabled state for a registered non-blocked action."""
        spec = self.require(action_name)
        if enabled and action_name in ALWAYS_BLOCKED_ACTIONS:
            raise ActionValidationError(f"Blocked action '{action_name}' cannot be enabled.")
        updated = ToolSpec(
            name=spec.name,
            description=spec.description,
            arguments=spec.arguments,
            tier=spec.tier,
            requires_confirmation=spec.requires_confirmation,
            timeout_seconds=spec.timeout_seconds,
            enabled=enabled,
            target_arg=spec.target_arg,
        )
        self._tools[action_name] = updated

    def list_tools(self, *, include_disabled: bool = False) -> list[ToolSpec]:
        """Return registered tool specifications."""
        if include_disabled:
            return list(self._tools.values())
        return [spec for spec in self._tools.values() if spec.enabled]

    def validate_arguments(self, action_name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        """Validate required fields, allowed keys, and strict types for an action."""
        if not isinstance(arguments, Mapping):
            raise ActionValidationError("Action arguments must be a JSON object.")

        spec = self.require(action_name)
        spec_by_name = {arg.name: arg for arg in spec.arguments}

        unknown_keys = [key for key in arguments if key not in spec_by_name]
        if unknown_keys:
            joined = ", ".join(sorted(unknown_keys))
            raise ActionValidationError(f"Unexpected argument(s) for '{action_name}': {joined}.")

        normalized: dict[str, Any] = {}
        for arg in spec.arguments:
            if arg.name not in arguments or arguments[arg.name] is None:
                if arg.required:
                    raise ActionValidationError(
                        f"Missing required argument '{arg.name}' for '{action_name}'."
                    )
                continue
            normalized[arg.name] = _check_arg_type(arg.name, arguments[arg.name], arg.arg_type)

        return normalized

    def extract_target(self, action_name: str, arguments: Mapping[str, Any]) -> str:
        """Return normalized primary target string for an action request."""
        spec = self.require(action_name)
        if spec.target_arg and spec.target_arg in arguments:
            return str(arguments[spec.target_arg])
        return ""

    def prompt_catalog(self) -> list[dict[str, Any]]:
        """Build a compact catalog of enabled tools for local LLM intent classification."""
        catalog: list[dict[str, Any]] = []
        for spec in self.list_tools(include_disabled=False):
            catalog.append(
                {
                    "intent": spec.name,
                    "description": spec.description,
                    "required_args": list(spec.required_args),
                    "optional_args": list(spec.optional_args),
                    "arg_types": {k: v.value for k, v in spec.arg_types.items()},
                }
            )
        return catalog


def default_tool_registry(default_timeout: float = 20.0) -> ToolRegistry:
    """Create the default Phase 4 tool registry aligned with policy tiers."""
    registry = ToolRegistry()
    specs = (
        ToolSpec(
            name="open_app",
            description=(
                "Open a Windows desktop application (discovered from Start Menu or allowlist)."
            ),
            arguments=(
                ToolArgumentSpec("app_name", ArgType.STR, True, "Application name or role."),
                ToolArgumentSpec(
                    "path",
                    ArgType.STR,
                    False,
                    "Optional approved folder path (e.g., Desktop or Downloads).",
                ),
            ),
            tier=ActionTier.SAFE,
            requires_confirmation=False,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="app_name",
        ),
        ToolSpec(
            name="discover_apps",
            description="Discover installed Windows desktop applications on this PC.",
            arguments=(
                ToolArgumentSpec("query", ArgType.STR, False, "Optional app search keyword."),
                ToolArgumentSpec("refresh", ArgType.BOOL, False, "Rescan Start Menu shortcuts."),
            ),
            tier=ActionTier.SAFE,
            requires_confirmation=False,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="query",
        ),
        ToolSpec(
            name="list_running_apps",
            description="List currently running desktop applications.",
            arguments=(),
            tier=ActionTier.SAFE,
            requires_confirmation=False,
            timeout_seconds=default_timeout,
            enabled=True,
        ),
        ToolSpec(
            name="list_directory",
            description="List files and folders inside an approved directory.",
            arguments=(
                ToolArgumentSpec("directory", ArgType.STR, False, "Optional approved folder path."),
                ToolArgumentSpec("extension", ArgType.STR, False, "Optional extension filter."),
            ),
            tier=ActionTier.SAFE,
            requires_confirmation=False,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="directory",
        ),
        ToolSpec(
            name="search_files",
            description=(
                "Search for files or folders matching a query inside approved directories."
            ),
            arguments=(
                ToolArgumentSpec("query", ArgType.STR, True, "Filename or search term."),
                ToolArgumentSpec("directory", ArgType.STR, False, "Optional directory path."),
                ToolArgumentSpec("extension", ArgType.STR, False, "Optional file extension."),
            ),
            tier=ActionTier.SAFE,
            requires_confirmation=False,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="query",
        ),
        ToolSpec(
            name="get_file_info",
            description="Report file size, extension, and modification date for an approved file.",
            arguments=(
                ToolArgumentSpec("path", ArgType.STR, True, "Approved file or folder path."),
            ),
            tier=ActionTier.SAFE,
            requires_confirmation=False,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="path",
        ),
        ToolSpec(
            name="open_file",
            description="Open a file inside an approved user directory.",
            arguments=(ToolArgumentSpec("path", ArgType.STR, True, "Approved file path."),),
            tier=ActionTier.SAFE,
            requires_confirmation=False,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="path",
        ),
        ToolSpec(
            name="read_document",
            description="Read text content from an approved local document.",
            arguments=(ToolArgumentSpec("path", ArgType.STR, True, "Approved document path."),),
            tier=ActionTier.SAFE,
            requires_confirmation=False,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="path",
        ),
        ToolSpec(
            name="summarize_document",
            description="Read and summarize an approved local text document (TXT, MD, CSV, JSON).",
            arguments=(
                ToolArgumentSpec("path", ArgType.STR, True, "Approved document path."),
                ToolArgumentSpec(
                    "focus", ArgType.STR, False, "Optional focus topic for the summary."
                ),
            ),
            tier=ActionTier.SAFE,
            requires_confirmation=False,
            timeout_seconds=max(default_timeout, 45.0),
            enabled=True,
            target_arg="path",
        ),
        ToolSpec(
            name="get_system_stats",
            description="Read local CPU and RAM usage statistics.",
            arguments=(ToolArgumentSpec("metric", ArgType.STR, False, "cpu, ram, or all."),),
            tier=ActionTier.SAFE,
            requires_confirmation=False,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="metric",
        ),
        ToolSpec(
            name="get_battery_status",
            description="Check laptop battery percentage and charging status.",
            arguments=(),
            tier=ActionTier.SAFE,
            requires_confirmation=False,
            timeout_seconds=default_timeout,
            enabled=True,
        ),
        ToolSpec(
            name="get_disk_space",
            description="Check available local disk space.",
            arguments=(ToolArgumentSpec("drive", ArgType.STR, False, "Optional drive letter."),),
            tier=ActionTier.SAFE,
            requires_confirmation=False,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="drive",
        ),
        ToolSpec(
            name="get_wifi_status",
            description="Check local Wi-Fi connection status and signal quality.",
            arguments=(),
            tier=ActionTier.SAFE,
            requires_confirmation=False,
            timeout_seconds=default_timeout,
            enabled=True,
        ),
        ToolSpec(
            name="get_internet_status",
            description="Check whether the PC has active internet connectivity.",
            arguments=(),
            tier=ActionTier.SAFE,
            requires_confirmation=False,
            timeout_seconds=default_timeout,
            enabled=True,
        ),
        ToolSpec(
            name="get_os_info",
            description="Report the local operating system version and hardware architecture.",
            arguments=(),
            tier=ActionTier.SAFE,
            requires_confirmation=False,
            timeout_seconds=default_timeout,
            enabled=True,
        ),
        ToolSpec(
            name="open_website",
            description="Open a safe external HTTPS website URL in the default browser.",
            arguments=(
                ToolArgumentSpec("url", ArgType.STR, True, "External HTTPS URL."),
                ToolArgumentSpec(
                    "preferred_browser", ArgType.STR, False, "Optional approved browser."
                ),
            ),
            tier=ActionTier.SAFE,
            requires_confirmation=False,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="url",
        ),
        ToolSpec(
            name="web_search",
            description="Search the web for a query using the default browser.",
            arguments=(
                ToolArgumentSpec("query", ArgType.STR, True, "Search query text."),
                ToolArgumentSpec(
                    "preferred_browser", ArgType.STR, False, "Optional approved browser."
                ),
                ToolArgumentSpec(
                    "site", ArgType.STR, False, "Optional search site (google or youtube)."
                ),
            ),
            tier=ActionTier.SAFE,
            requires_confirmation=False,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="query",
        ),
        ToolSpec(
            name="read_webpage",
            description="Read visible text from a safe external HTTPS webpage.",
            arguments=(ToolArgumentSpec("url", ArgType.STR, True, "External HTTPS URL."),),
            tier=ActionTier.SAFE,
            requires_confirmation=False,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="url",
        ),
        ToolSpec(
            name="summarize_webpage",
            description=(
                "Fetch visible text from a public HTTPS webpage and summarize it locally."
            ),
            arguments=(
                ToolArgumentSpec("url", ArgType.STR, True, "External HTTPS URL."),
                ToolArgumentSpec("focus", ArgType.STR, False, "Optional topic focus."),
            ),
            tier=ActionTier.SAFE,
            requires_confirmation=False,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="url",
        ),
        ToolSpec(
            name="download_file",
            description="Download a non-executable file from a public HTTPS URL into Downloads.",
            arguments=(
                ToolArgumentSpec("url", ArgType.STR, True, "External HTTPS URL."),
                ToolArgumentSpec("filename", ArgType.STR, False, "Optional target filename."),
                ToolArgumentSpec(
                    "directory", ArgType.STR, False, "Optional approved destination folder."
                ),
            ),
            tier=ActionTier.CONFIRM,
            requires_confirmation=True,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="url",
        ),
        # Phase 5 - Personal Memory, Task Management, and Reminders
        ToolSpec(
            name="remember_memory",
            description="Explicitly save a safe personal preference, fact, habit, or rule.",
            arguments=(
                ToolArgumentSpec("content", ArgType.STR, True, "Approved memory text."),
                ToolArgumentSpec("category", ArgType.STR, False, "Memory category."),
                ToolArgumentSpec("memory_key", ArgType.STR, False, "Optional memory key."),
            ),
            tier=ActionTier.SAFE,
            requires_confirmation=False,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="category",
        ),
        ToolSpec(
            name="update_memory",
            description="Explicitly update an existing saved memory after user request.",
            arguments=(
                ToolArgumentSpec("identifier", ArgType.STR, True, "Memory key, ID, or phrase."),
                ToolArgumentSpec("content", ArgType.STR, True, "Updated safe memory text."),
                ToolArgumentSpec("category", ArgType.STR, False, "Optional memory category."),
            ),
            tier=ActionTier.SAFE,
            requires_confirmation=False,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="identifier",
        ),
        ToolSpec(
            name="search_memories",
            description="Search explicitly saved personal memories by keyword or category.",
            arguments=(
                ToolArgumentSpec("query", ArgType.STR, True, "Search topic or keywords."),
                ToolArgumentSpec("category", ArgType.STR, False, "Optional category filter."),
            ),
            tier=ActionTier.SAFE,
            requires_confirmation=False,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="query",
        ),
        ToolSpec(
            name="list_memories",
            description="List saved personal memories, optionally filtered by category.",
            arguments=(
                ToolArgumentSpec("category", ArgType.STR, False, "Optional category filter."),
            ),
            tier=ActionTier.SAFE,
            requires_confirmation=False,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="category",
        ),
        ToolSpec(
            name="forget_memory",
            description="Forget a saved personal memory after explicit confirmation.",
            arguments=(
                ToolArgumentSpec("identifier", ArgType.STR, True, "Memory key, ID, or phrase."),
            ),
            tier=ActionTier.CONFIRM,
            requires_confirmation=True,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="identifier",
        ),
        ToolSpec(
            name="create_task",
            description="Create a personal task with optional priority and due date.",
            arguments=(
                ToolArgumentSpec("title", ArgType.STR, True, "Task title."),
                ToolArgumentSpec("description", ArgType.STR, False, "Optional description."),
                ToolArgumentSpec("priority", ArgType.STR, False, "low, medium, high, or urgent."),
                ToolArgumentSpec("due_at", ArgType.STR, False, "Optional due date/time."),
            ),
            tier=ActionTier.SAFE,
            requires_confirmation=False,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="title",
        ),
        ToolSpec(
            name="get_task",
            description="Inspect full details of a single personal task by ID or title.",
            arguments=(ToolArgumentSpec("identifier", ArgType.STR, True, "Task ID or title."),),
            tier=ActionTier.SAFE,
            requires_confirmation=False,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="identifier",
        ),
        ToolSpec(
            name="list_tasks",
            description="List personal tasks by status, priority, or overdue state.",
            arguments=(
                ToolArgumentSpec("status", ArgType.STR, False, "Task status filter."),
                ToolArgumentSpec("priority", ArgType.STR, False, "Priority filter."),
                ToolArgumentSpec("overdue_only", ArgType.BOOL, False, "Only show overdue tasks."),
            ),
            tier=ActionTier.SAFE,
            requires_confirmation=False,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="status",
        ),
        ToolSpec(
            name="search_tasks",
            description="Search personal tasks by title or description keywords.",
            arguments=(
                ToolArgumentSpec("query", ArgType.STR, True, "Search keywords."),
                ToolArgumentSpec("status", ArgType.STR, False, "Optional status filter."),
                ToolArgumentSpec("priority", ArgType.STR, False, "Optional priority filter."),
            ),
            tier=ActionTier.SAFE,
            requires_confirmation=False,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="query",
        ),
        ToolSpec(
            name="update_task",
            description="Update a task title, description, priority, or due date.",
            arguments=(
                ToolArgumentSpec("identifier", ArgType.STR, True, "Task ID or title."),
                ToolArgumentSpec("title", ArgType.STR, False, "New title."),
                ToolArgumentSpec("description", ArgType.STR, False, "New description."),
                ToolArgumentSpec("priority", ArgType.STR, False, "New priority."),
                ToolArgumentSpec("due_at", ArgType.STR, False, "New due date/time."),
            ),
            tier=ActionTier.SAFE,
            requires_confirmation=False,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="identifier",
        ),
        ToolSpec(
            name="complete_task",
            description="Mark a personal task as completed.",
            arguments=(ToolArgumentSpec("identifier", ArgType.STR, True, "Task ID or title."),),
            tier=ActionTier.SAFE,
            requires_confirmation=False,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="identifier",
        ),
        ToolSpec(
            name="cancel_task",
            description="Cancel a personal task after explicit user confirmation.",
            arguments=(ToolArgumentSpec("identifier", ArgType.STR, True, "Task ID or title."),),
            tier=ActionTier.CONFIRM,
            requires_confirmation=True,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="identifier",
        ),
        ToolSpec(
            name="delete_task",
            description="Permanently delete a personal task after explicit user confirmation.",
            arguments=(ToolArgumentSpec("identifier", ArgType.STR, True, "Task ID or title."),),
            tier=ActionTier.CONFIRM,
            requires_confirmation=True,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="identifier",
        ),
        ToolSpec(
            name="create_reminder",
            description="Schedule a local reminder at a date/time with optional task context.",
            arguments=(
                ToolArgumentSpec("title", ArgType.STR, True, "Reminder title."),
                ToolArgumentSpec("remind_at", ArgType.STR, True, "Date/time expression."),
                ToolArgumentSpec("message", ArgType.STR, False, "Optional reminder details."),
            ),
            tier=ActionTier.SAFE,
            requires_confirmation=False,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="title",
        ),
        ToolSpec(
            name="get_reminder",
            description="Inspect full details of a single reminder by ID or title.",
            arguments=(ToolArgumentSpec("identifier", ArgType.STR, True, "Reminder ID or title."),),
            tier=ActionTier.SAFE,
            requires_confirmation=False,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="identifier",
        ),
        ToolSpec(
            name="list_reminders",
            description="List active, triggered, completed, or cancelled reminders.",
            arguments=(ToolArgumentSpec("status", ArgType.STR, False, "Reminder status filter."),),
            tier=ActionTier.SAFE,
            requires_confirmation=False,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="status",
        ),
        ToolSpec(
            name="snooze_reminder",
            description="Snooze an active or triggered reminder for a number of minutes.",
            arguments=(
                ToolArgumentSpec("identifier", ArgType.STR, False, "Reminder ID or title."),
                ToolArgumentSpec("minutes", ArgType.INT, False, "Minutes to snooze."),
            ),
            tier=ActionTier.SAFE,
            requires_confirmation=False,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="identifier",
        ),
        ToolSpec(
            name="complete_reminder",
            description="Mark a reminder as completed.",
            arguments=(
                ToolArgumentSpec("identifier", ArgType.STR, False, "Reminder ID or title."),
            ),
            tier=ActionTier.SAFE,
            requires_confirmation=False,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="identifier",
        ),
        ToolSpec(
            name="dismiss_reminder",
            description="Dismiss a scheduled or triggered reminder after explicit confirmation.",
            arguments=(
                ToolArgumentSpec("identifier", ArgType.STR, False, "Reminder ID or title."),
            ),
            tier=ActionTier.CONFIRM,
            requires_confirmation=True,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="identifier",
        ),
        ToolSpec(
            name="cancel_reminder",
            description="Cancel a reminder after explicit confirmation.",
            arguments=(
                ToolArgumentSpec("identifier", ArgType.STR, False, "Reminder ID or title."),
            ),
            tier=ActionTier.CONFIRM,
            requires_confirmation=True,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="identifier",
        ),
        ToolSpec(
            name="delete_reminder",
            description="Permanently delete a reminder after explicit confirmation.",
            arguments=(ToolArgumentSpec("identifier", ArgType.STR, True, "Reminder ID or title."),),
            tier=ActionTier.CONFIRM,
            requires_confirmation=True,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="identifier",
        ),
        # Level 2 - Explicit confirmation required
        ToolSpec(
            name="create_folder",
            description="Create a new folder inside an approved user directory.",
            arguments=(ToolArgumentSpec("path", ArgType.STR, True, "Target folder path."),),
            tier=ActionTier.CONFIRM,
            requires_confirmation=True,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="path",
        ),
        ToolSpec(
            name="move_file",
            description="Move a file between approved user directories.",
            arguments=(
                ToolArgumentSpec("source_path", ArgType.STR, True, "Existing file path."),
                ToolArgumentSpec("destination_path", ArgType.STR, True, "Destination path."),
            ),
            tier=ActionTier.CONFIRM,
            requires_confirmation=True,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="source_path",
        ),
        ToolSpec(
            name="rename_file",
            description="Rename a file inside an approved user directory.",
            arguments=(
                ToolArgumentSpec("path", ArgType.STR, True, "Existing file path."),
                ToolArgumentSpec("new_name", ArgType.STR, True, "New filename."),
            ),
            tier=ActionTier.CONFIRM,
            requires_confirmation=True,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="path",
        ),
        ToolSpec(
            name="copy_file",
            description="Copy a file between approved user directories.",
            arguments=(
                ToolArgumentSpec("source_path", ArgType.STR, True, "Existing file path."),
                ToolArgumentSpec("destination_path", ArgType.STR, True, "Destination path."),
            ),
            tier=ActionTier.CONFIRM,
            requires_confirmation=True,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="source_path",
        ),
        ToolSpec(
            name="export_chat",
            description=(
                "Export a conversation transcript to an approved .md or .txt file "
                "after explicit confirmation."
            ),
            arguments=(
                ToolArgumentSpec(
                    "path", ArgType.STR, True, "Destination .md or .txt path in approved roots."
                ),
                ToolArgumentSpec(
                    "conversation_id", ArgType.INT, False, "Optional conversation ID to export."
                ),
                ToolArgumentSpec("format", ArgType.STR, False, "Optional format: md or txt."),
            ),
            tier=ActionTier.CONFIRM,
            requires_confirmation=True,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="path",
        ),
        ToolSpec(
            name="close_app",
            description="Close a running approved desktop application.",
            arguments=(ToolArgumentSpec("app_name", ArgType.STR, True, "Application name."),),
            tier=ActionTier.CONFIRM,
            requires_confirmation=True,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="app_name",
        ),
        ToolSpec(
            name="switch_app",
            description="Bring a running approved desktop application to the foreground.",
            arguments=(ToolArgumentSpec("app_name", ArgType.STR, True, "Application name."),),
            tier=ActionTier.CONFIRM,
            requires_confirmation=True,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="app_name",
        ),
        ToolSpec(
            name="set_volume",
            description="Set the system speaker volume level from 0 to 100.",
            arguments=(ToolArgumentSpec("level", ArgType.INT, True, "Volume percentage (0-100)."),),
            tier=ActionTier.CONFIRM,
            requires_confirmation=True,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="level",
        ),
        ToolSpec(
            name="take_screenshot",
            description="Capture a desktop screenshot into the NEXA screenshots folder.",
            arguments=(ToolArgumentSpec("filename", ArgType.STR, False, "Optional filename."),),
            tier=ActionTier.CONFIRM,
            requires_confirmation=True,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="filename",
        ),
        ToolSpec(
            name="lock_computer",
            description="Lock the Windows workstation.",
            arguments=(),
            tier=ActionTier.CONFIRM,
            requires_confirmation=True,
            timeout_seconds=default_timeout,
            enabled=True,
        ),
        ToolSpec(
            name="submit_web_form",
            description="Submit a web form on a safe HTTPS page after confirmation.",
            arguments=(ToolArgumentSpec("url", ArgType.STR, True, "External HTTPS URL."),),
            tier=ActionTier.CONFIRM,
            requires_confirmation=True,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="url",
        ),
        # Phase 6 - Controlled desktop keyboard & mouse input (Level 2 confirmation mandatory)
        ToolSpec(
            name="type_text",
            description="Type bounded safe text into an approved active desktop app window.",
            arguments=(
                ToolArgumentSpec("text", ArgType.STR, True, "Plain text to type."),
                ToolArgumentSpec(
                    "app_name", ArgType.STR, False, "Approved target app (e.g., notepad)."
                ),
                ToolArgumentSpec(
                    "open_app_first",
                    ArgType.BOOL,
                    False,
                    "Open and focus approved app before typing.",
                ),
                ToolArgumentSpec(
                    "save_path",
                    ArgType.STR,
                    False,
                    "Optional approved file path (e.g. Desktop/note.txt) to save text.",
                ),
            ),
            tier=ActionTier.CONFIRM,
            requires_confirmation=True,
            timeout_seconds=min(default_timeout, 10.0),
            enabled=True,
            target_arg="app_name",
        ),
        ToolSpec(
            name="press_key",
            description="Press a single allowlisted editing/navigation key in an approved window.",
            arguments=(
                ToolArgumentSpec("key", ArgType.STR, True, "Allowlisted key name."),
                ToolArgumentSpec(
                    "app_name", ArgType.STR, False, "Approved target app (e.g., notepad)."
                ),
                ToolArgumentSpec("repeat", ArgType.INT, False, "Repeat count (1-10)."),
                ToolArgumentSpec(
                    "open_app_first",
                    ArgType.BOOL,
                    False,
                    "Open and focus approved app before key press.",
                ),
            ),
            tier=ActionTier.CONFIRM,
            requires_confirmation=True,
            timeout_seconds=min(default_timeout, 10.0),
            enabled=True,
            target_arg="key",
        ),
        ToolSpec(
            name="send_hotkey",
            description="Send an allowlisted non-destructive keyboard shortcut (e.g. ctrl+s).",
            arguments=(
                ToolArgumentSpec("keys", ArgType.STR, True, "Allowlisted shortcut combo."),
                ToolArgumentSpec(
                    "app_name", ArgType.STR, False, "Approved target app (e.g., notepad)."
                ),
                ToolArgumentSpec(
                    "open_app_first",
                    ArgType.BOOL,
                    False,
                    "Open and focus approved app before shortcut.",
                ),
            ),
            tier=ActionTier.CONFIRM,
            requires_confirmation=True,
            timeout_seconds=min(default_timeout, 10.0),
            enabled=True,
            target_arg="keys",
        ),
        ToolSpec(
            name="click_mouse",
            description="Click bounded coordinates inside an approved active desktop window.",
            arguments=(
                ToolArgumentSpec("x", ArgType.INT, True, "Screen X coordinate."),
                ToolArgumentSpec("y", ArgType.INT, True, "Screen Y coordinate."),
                ToolArgumentSpec(
                    "app_name", ArgType.STR, True, "Approved target app (e.g., notepad)."
                ),
                ToolArgumentSpec("button", ArgType.STR, False, "left, right, or double."),
                ToolArgumentSpec(
                    "open_app_first",
                    ArgType.BOOL,
                    False,
                    "Open and focus approved app before clicking.",
                ),
            ),
            tier=ActionTier.CONFIRM,
            requires_confirmation=True,
            timeout_seconds=min(default_timeout, 10.0),
            enabled=True,
            target_arg="app_name",
        ),
        ToolSpec(
            name="write_notepad_note",
            description=(
                "Compose a self-intro, topic explanation, or live system/date/time note "
                "and write it into Notepad."
            ),
            arguments=(
                ToolArgumentSpec(
                    "items",
                    ArgType.STR,
                    True,
                    "Items: self_intro,topic,cpu,ram,storage,battery,wifi,time,date.",
                ),
                ToolArgumentSpec("app_name", ArgType.STR, False, "Approved target app (notepad)."),
                ToolArgumentSpec("topic", ArgType.STR, False, "Optional AI research/note topic."),
                ToolArgumentSpec(
                    "open_app_first",
                    ArgType.BOOL,
                    False,
                    "Open and focus Notepad before typing.",
                ),
                ToolArgumentSpec(
                    "new_tab",
                    ArgType.BOOL,
                    False,
                    "Open a fresh Notepad tab (ctrl+n) before writing.",
                ),
                ToolArgumentSpec(
                    "web_research",
                    ArgType.BOOL,
                    False,
                    "Fetch optional public HTTPS summary before local AI composition.",
                ),
                ToolArgumentSpec(
                    "save_path",
                    ArgType.STR,
                    False,
                    "Optional approved file path (e.g. Desktop/introduction.txt) to save.",
                ),
            ),
            tier=ActionTier.CONFIRM,
            requires_confirmation=True,
            timeout_seconds=max(default_timeout, 40.0),
            enabled=True,
            target_arg="items",
        ),
        ToolSpec(
            name="calculate_in_calculator",
            description="Open Windows Calculator and compute a safe arithmetic expression.",
            arguments=(
                ToolArgumentSpec(
                    "expression",
                    ArgType.STR,
                    True,
                    "Arithmetic expression with numbers and +, -, *, /, ( ).",
                ),
            ),
            tier=ActionTier.CONFIRM,
            requires_confirmation=True,
            timeout_seconds=default_timeout,
            enabled=True,
            target_arg="expression",
        ),
        ToolSpec(
            name="read_notepad",
            description="Read visible text currently inside the approved Notepad window.",
            arguments=(
                ToolArgumentSpec("app_name", ArgType.STR, False, "Approved target app (notepad)."),
                ToolArgumentSpec(
                    "open_app_first",
                    ArgType.BOOL,
                    False,
                    "Focus Notepad window before reading.",
                ),
            ),
            tier=ActionTier.CONFIRM,
            requires_confirmation=True,
            timeout_seconds=min(default_timeout, 15.0),
            enabled=True,
            target_arg="app_name",
        ),
        ToolSpec(
            name="append_notepad",
            description=("Append text, topic notes, or live system/date/time details to Notepad."),
            arguments=(
                ToolArgumentSpec("text", ArgType.STR, False, "Literal text to append."),
                ToolArgumentSpec("items", ArgType.STR, False, "Composed note items to append."),
                ToolArgumentSpec("topic", ArgType.STR, False, "Optional topic note to append."),
                ToolArgumentSpec("app_name", ArgType.STR, False, "Approved target app (notepad)."),
                ToolArgumentSpec(
                    "open_app_first",
                    ArgType.BOOL,
                    False,
                    "Open and focus Notepad before appending.",
                ),
                ToolArgumentSpec(
                    "web_research",
                    ArgType.BOOL,
                    False,
                    "Fetch optional public HTTPS summary before local AI composition.",
                ),
            ),
            tier=ActionTier.CONFIRM,
            requires_confirmation=True,
            timeout_seconds=max(default_timeout, 40.0),
            enabled=True,
            target_arg="app_name",
        ),
        ToolSpec(
            name="clear_notepad",
            description="Clear text inside the active approved Notepad window after confirmation.",
            arguments=(
                ToolArgumentSpec("app_name", ArgType.STR, False, "Approved target app (notepad)."),
                ToolArgumentSpec(
                    "open_app_first",
                    ArgType.BOOL,
                    False,
                    "Focus Notepad before clearing text.",
                ),
            ),
            tier=ActionTier.CONFIRM,
            requires_confirmation=True,
            timeout_seconds=min(default_timeout, 15.0),
            enabled=True,
            target_arg="app_name",
        ),
        # Level 3 - Restricted / disabled by default
        ToolSpec(
            name="delete_file",
            description="Delete a file inside an approved directory (restricted).",
            arguments=(ToolArgumentSpec("path", ArgType.STR, True, "Approved file path."),),
            tier=ActionTier.RESTRICTED,
            requires_confirmation=True,
            timeout_seconds=default_timeout,
            enabled=False,
            target_arg="path",
        ),
        ToolSpec(
            name="run_shell",
            description="Execute arbitrary shell commands (permanently blocked).",
            arguments=(ToolArgumentSpec("command", ArgType.STR, True, "Shell command."),),
            tier=ActionTier.RESTRICTED,
            requires_confirmation=True,
            timeout_seconds=default_timeout,
            enabled=False,
            target_arg="command",
        ),
        ToolSpec(
            name="run_powershell",
            description="Execute arbitrary PowerShell commands (permanently blocked).",
            arguments=(ToolArgumentSpec("command", ArgType.STR, True, "PowerShell script."),),
            tier=ActionTier.RESTRICTED,
            requires_confirmation=True,
            timeout_seconds=default_timeout,
            enabled=False,
            target_arg="command",
        ),
        ToolSpec(
            name="install_software",
            description="Install software packages (permanently blocked).",
            arguments=(ToolArgumentSpec("target", ArgType.STR, True, "Installer target."),),
            tier=ActionTier.RESTRICTED,
            requires_confirmation=True,
            timeout_seconds=default_timeout,
            enabled=False,
            target_arg="target",
        ),
        ToolSpec(
            name="modify_system_dir",
            description="Modify Windows system directories (permanently blocked).",
            arguments=(ToolArgumentSpec("path", ArgType.STR, True, "System path."),),
            tier=ActionTier.RESTRICTED,
            requires_confirmation=True,
            timeout_seconds=default_timeout,
            enabled=False,
            target_arg="path",
        ),
        ToolSpec(
            name="edit_registry",
            description="Modify Windows registry keys (permanently blocked).",
            arguments=(ToolArgumentSpec("key", ArgType.STR, True, "Registry path."),),
            tier=ActionTier.RESTRICTED,
            requires_confirmation=True,
            timeout_seconds=default_timeout,
            enabled=False,
            target_arg="key",
        ),
        ToolSpec(
            name="shutdown_pc",
            description="Shut down the computer (permanently blocked).",
            arguments=(),
            tier=ActionTier.RESTRICTED,
            requires_confirmation=True,
            timeout_seconds=default_timeout,
            enabled=False,
        ),
        ToolSpec(
            name="restart_pc",
            description="Restart the computer (permanently blocked).",
            arguments=(),
            tier=ActionTier.RESTRICTED,
            requires_confirmation=True,
            timeout_seconds=default_timeout,
            enabled=False,
        ),
        ToolSpec(
            name="access_sensitive_data",
            description="Read protected credentials or system secrets (permanently blocked).",
            arguments=(ToolArgumentSpec("target", ArgType.STR, True, "Target resource."),),
            tier=ActionTier.RESTRICTED,
            requires_confirmation=True,
            timeout_seconds=default_timeout,
            enabled=False,
            target_arg="target",
        ),
        ToolSpec(
            name="web_purchase",
            description="Perform online purchases or payments (permanently blocked).",
            arguments=(ToolArgumentSpec("url", ArgType.STR, True, "Target URL."),),
            tier=ActionTier.RESTRICTED,
            requires_confirmation=True,
            timeout_seconds=default_timeout,
            enabled=False,
            target_arg="url",
        ),
        ToolSpec(
            name="financial_transaction",
            description="Execute financial transactions online (permanently blocked).",
            arguments=(ToolArgumentSpec("url", ArgType.STR, True, "Target URL."),),
            tier=ActionTier.RESTRICTED,
            requires_confirmation=True,
            timeout_seconds=default_timeout,
            enabled=False,
            target_arg="url",
        ),
        ToolSpec(
            name="submit_credentials",
            description="Submit passwords, logins, or secrets (permanently blocked).",
            arguments=(ToolArgumentSpec("url", ArgType.STR, True, "Target URL."),),
            tier=ActionTier.RESTRICTED,
            requires_confirmation=True,
            timeout_seconds=default_timeout,
            enabled=False,
            target_arg="url",
        ),
        ToolSpec(
            name="bypass_captcha",
            description="Bypass CAPTCHA or anti-bot checks (permanently blocked).",
            arguments=(ToolArgumentSpec("url", ArgType.STR, True, "Target URL."),),
            tier=ActionTier.RESTRICTED,
            requires_confirmation=True,
            timeout_seconds=default_timeout,
            enabled=False,
            target_arg="url",
        ),
        ToolSpec(
            name="run_page_javascript",
            description="Execute arbitrary JavaScript in browser pages (permanently blocked).",
            arguments=(ToolArgumentSpec("script", ArgType.STR, True, "Script."),),
            tier=ActionTier.RESTRICTED,
            requires_confirmation=True,
            timeout_seconds=default_timeout,
            enabled=False,
            target_arg="script",
        ),
        ToolSpec(
            name="access_browser_profile",
            description="Access Chrome or Edge user profile data (permanently blocked).",
            arguments=(ToolArgumentSpec("target", ArgType.STR, True, "Profile target."),),
            tier=ActionTier.RESTRICTED,
            requires_confirmation=True,
            timeout_seconds=default_timeout,
            enabled=False,
            target_arg="target",
        ),
        ToolSpec(
            name="type_password",
            description="Enter passwords or secrets into password fields (permanently blocked).",
            arguments=(ToolArgumentSpec("text", ArgType.STR, True, "Secret text."),),
            tier=ActionTier.RESTRICTED,
            requires_confirmation=True,
            timeout_seconds=default_timeout,
            enabled=False,
            target_arg="text",
        ),
        ToolSpec(
            name="run_keyboard_macro",
            description="Execute unrestricted arbitrary keyboard/mouse macros (blocked).",
            arguments=(ToolArgumentSpec("macro", ArgType.STR, True, "Macro steps."),),
            tier=ActionTier.RESTRICTED,
            requires_confirmation=True,
            timeout_seconds=default_timeout,
            enabled=False,
            target_arg="macro",
        ),
        ToolSpec(
            name="inject_elevated_input",
            description="Inject input into elevated or system windows (permanently blocked).",
            arguments=(ToolArgumentSpec("target", ArgType.STR, True, "Elevated target."),),
            tier=ActionTier.RESTRICTED,
            requires_confirmation=True,
            timeout_seconds=default_timeout,
            enabled=False,
            target_arg="target",
        ),
    )
    for spec in specs:
        registry.register(spec)
    return registry
