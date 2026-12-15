"""Confirmation dialog for Level 2 desktop automation actions."""

from __future__ import annotations

import html
from pathlib import Path
from urllib.parse import unquote, urlparse

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from nexa.automation.models import ActionRequest, ActionTier

_ACTION_TITLES: dict[str, str] = {
    "close_app": "Close Application",
    "switch_app": "Switch Application Window",
    "set_volume": "Change Speaker Volume",
    "take_screenshot": "Capture Desktop Screenshot",
    "lock_computer": "Lock Windows Workstation",
    "create_folder": "Create Folder",
    "move_file": "Move File",
    "rename_file": "Rename File",
    "copy_file": "Copy File",
    "export_chat": "Export Conversation Transcript",
    "download_file": "Download File from HTTPS URL",
    "submit_web_form": "Submit Web Form",
    "forget_memory": "Forget Personal Memory",
    "cancel_task": "Cancel Personal Task",
    "delete_task": "Delete Personal Task",
    "dismiss_reminder": "Dismiss Reminder",
    "cancel_reminder": "Cancel Reminder",
    "delete_reminder": "Delete Reminder",
    "type_text": "Type Text in Application",
    "press_key": "Press Keyboard Key",
    "send_hotkey": "Send Keyboard Shortcut",
    "click_mouse": "Click Inside Application Window",
    "write_notepad_note": "Compose & Write Note in Notepad",
    "read_notepad": "Read Notepad Content",
    "append_notepad": "Append Content to Notepad",
    "clear_notepad": "Clear Text Inside Notepad",
}


class AutomationConfirmationDialog(QDialog):
    """Explicit Level 2 approval prompt showing action, target, tier, and Approve/Cancel."""

    def __init__(
        self,
        request: ActionRequest,
        tier: ActionTier,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._request = request
        self._tier = tier

        self.setWindowTitle("NEXA Security Confirmation")
        self.setModal(True)
        self.setMinimumWidth(410)
        self.setWindowFlag(Qt.WindowType.WindowContextHelpButtonHint, False)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        heading = QLabel("Confirm Desktop Action", self)
        heading.setObjectName("ChatTitleLabel")
        root.addWidget(heading)

        card = QFrame(self)
        card.setObjectName("HeaderBar")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(12, 10, 12, 10)
        card_layout.setSpacing(6)

        friendly_name = html.escape(_ACTION_TITLES.get(request.action_name, request.action_name))
        safe_action_name = html.escape(request.action_name)
        self.action_label = QLabel(
            f"<b>Action:</b> {friendly_name} (<code>{safe_action_name}</code>)", card
        )
        self.action_label.setTextFormat(Qt.TextFormat.RichText)
        self.action_label.setWordWrap(True)

        target_display = self._format_target(request)
        self.target_label = QLabel(f"<b>Target / Setting:</b> {target_display}", card)
        self.target_label.setTextFormat(Qt.TextFormat.RichText)
        self.target_label.setWordWrap(True)

        tier_text = (
            "Level 2 – Confirmation Required" if tier == ActionTier.CONFIRM else f"{tier.value}"
        )
        self.tier_label = QLabel(f"<b>Permission Level:</b> {tier_text}", card)
        self.tier_label.setTextFormat(Qt.TextFormat.RichText)

        card_layout.addWidget(self.action_label)
        card_layout.addWidget(self.target_label)
        card_layout.addWidget(self.tier_label)
        root.addWidget(card)

        notice = QLabel(
            "NEXA never executes Level 2 system actions without your explicit approval.",
            self,
        )
        notice.setWordWrap(True)
        root.addWidget(notice)

        buttons = QHBoxLayout()
        buttons.addStretch(1)

        self.cancel_button = QPushButton("Cancel", self)
        self.cancel_button.setDefault(True)
        self.cancel_button.setAutoDefault(True)
        self.cancel_button.clicked.connect(self.reject)

        self.approve_button = QPushButton("Approve", self)
        self.approve_button.setObjectName("PrimaryButton")
        self.approve_button.clicked.connect(self.accept)

        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.approve_button)
        root.addLayout(buttons)

    @staticmethod
    def _format_target(request: ActionRequest) -> str:
        """Render clean human-readable target and parameters for confirmation."""
        if request.action_name == "export_chat":
            dest_path = html.escape(str(request.params.get("path") or request.target))
            fmt = html.escape(str(request.params.get("format") or "md").upper())
            conv_id = html.escape(str(request.params.get("conversation_id") or "current"))
            return f"File: {dest_path} | Format: {fmt} | Conversation: #{conv_id}"
        if request.action_name == "download_file":
            raw_url = str(request.params.get("url", request.target))
            url = html.escape(raw_url)
            directory = html.escape(
                str(request.params.get("directory") or "Approved Downloads directory")
            )
            raw_fname = request.params.get("filename")
            fname_text = (
                str(raw_fname)
                if raw_fname
                else (Path(unquote(urlparse(raw_url).path)).name or "(server filename)")
            )
            fname = html.escape(fname_text)
            return f"URL: {url} | Directory: {directory} | Filename: {fname}"
        if request.action_name == "type_text":
            app_name = html.escape(
                str(request.params.get("app_name") or request.target or "notepad")
            )
            prefix = "Open &amp; Focus " if request.params.get("open_app_first") else "App: "
            raw_text = str(request.params.get("text") or "")
            preview = raw_text[:120] + ("..." if len(raw_text) > 120 else "")
            return (
                f"{prefix}{app_name} | Length: {len(raw_text)} chars | Text: {html.escape(preview)}"
            )
        if request.action_name == "write_notepad_note":
            app_name = html.escape(str(request.params.get("app_name") or "notepad"))
            prefix = "Open &amp; Focus " if request.params.get("open_app_first", True) else "App: "
            raw_items = str(request.params.get("items") or request.target or "")
            label_map = {
                "self_intro": "NEXA Self-Introduction",
                "topic": "Topic Note",
                "cpu": "CPU Usage",
                "ram": "RAM Usage",
                "storage": "Disk Storage",
                "battery": "Battery Status",
                "wifi": "Wi-Fi Status",
                "time": "Current Time",
                "date": "Current Date",
            }
            labels = [
                label_map.get(part.strip(), html.escape(part.strip()))
                for part in raw_items.split(",")
                if part.strip()
            ]
            details = [f"{prefix}{app_name} | Items: {', '.join(labels) if labels else 'Note'}"]
            if request.params.get("topic"):
                details.append(f"Topic: {html.escape(str(request.params['topic']))}")
            if request.params.get("new_tab"):
                details.append("New Tab: Yes")
            if request.params.get("web_research"):
                details.append("Web Research: Yes")
            return " | ".join(details)
        if request.action_name in {"read_notepad", "clear_notepad"}:
            app_name = html.escape(str(request.params.get("app_name") or "notepad"))
            prefix = "Open &amp; Focus " if request.params.get("open_app_first", True) else "App: "
            op_label = (
                "Read all text" if request.action_name == "read_notepad" else "Clear all text"
            )
            return f"{prefix}{app_name} | {op_label}"
        if request.action_name == "append_notepad":
            app_name = html.escape(str(request.params.get("app_name") or "notepad"))
            prefix = "Open &amp; Focus " if request.params.get("open_app_first", True) else "App: "
            if request.params.get("topic"):
                topic_esc = html.escape(str(request.params["topic"]))
                return f"{prefix}{app_name} | Append Topic: {topic_esc}"
            if request.params.get("items"):
                items_esc = html.escape(str(request.params["items"]))
                return f"{prefix}{app_name} | Append Items: {items_esc}"
            raw_text = str(request.params.get("text") or "")
            preview = raw_text[:100] + ("..." if len(raw_text) > 100 else "")
            return f"{prefix}{app_name} | Append Text: {html.escape(preview)}"
        if request.action_name == "click_mouse":
            app_name = html.escape(
                str(request.params.get("app_name") or request.target or "notepad")
            )
            prefix = "Open &amp; Focus " if request.params.get("open_app_first") else "App: "
            btn = html.escape(str(request.params.get("button") or "left"))
            x_coord = html.escape(str(request.params.get("x", "?")))
            y_coord = html.escape(str(request.params.get("y", "?")))
            return f"{prefix}{app_name} | Button: {btn} | Coordinates: ({x_coord}, {y_coord})"
        if request.params:
            parts = [
                f"{html.escape(str(key))}={html.escape(str(val))}"
                for key, val in request.params.items()
            ]
            return ", ".join(parts)
        if request.target:
            return html.escape(request.target)
        return "Current Windows workstation"
