"""Read-only PySide6 Activity panel showing sanitized automation audit history."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

from PySide6.QtCore import QObject, Qt, QThread, Signal, Slot
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from nexa.core.exceptions import NexaError
from nexa.security.validators import sanitize_audit_text
from nexa.storage.models import AuditLogRecord
from nexa.storage.repositories import AuditLogRepository
from nexa.tasks.datetime_parser import resolve_timezone

logger = logging.getLogger(__name__)

_OUTCOME_LABELS: dict[tuple[str, str], str] = {
    ("auto_allowed", "success"): "Allowed",
    ("confirmed", "success"): "Confirmed",
    ("denied", "rejected"): "Denied",
    ("blocked", "rejected"): "Blocked",
}

_EXECUTION_FALLBACK_LABELS: dict[str, str] = {
    "success": "Success",
    "cancelled": "Cancelled",
    "rejected": "Rejected",
    "failed": "Failed",
    "timeout": "Timed Out",
    "clarify": "Clarification",
    "duplicate": "Duplicate Skipped",
}


def _fmt_local_timestamp(utc_iso: str | None) -> str:
    if not utc_iso:
        return "-"
    try:
        dt = datetime.fromisoformat(utc_iso.replace("Z", "+00:00"))
        return dt.astimezone(resolve_timezone(None)).strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        return sanitize_audit_text(utc_iso, max_length=32) or "-"


def format_audit_display_text(record: AuditLogRecord) -> str:
    """Format a single AuditLogRecord safely using redacted fields only."""
    approval = record.approval_status.strip().lower()
    execution = record.execution_status.strip().lower()
    outcome = _OUTCOME_LABELS.get(
        (approval, execution),
        _EXECUTION_FALLBACK_LABELS.get(execution, execution.capitalize()),
    )
    ts = _fmt_local_timestamp(record.timestamp)
    action = sanitize_audit_text(record.action_name, max_length=64) or "action"
    target = sanitize_audit_text(record.target, max_length=140)
    line = f"[{outcome}] {ts} | {action}"
    if target:
        line = f"{line} -> {target}"
    if record.error_details:
        safe_err = sanitize_audit_text(record.error_details, max_length=160)
        if safe_err:
            line = f"{line} ({safe_err})"
    return line


class AuditLoadWorker(QObject):
    """Loads bounded, filtered audit records off the Qt GUI thread."""

    loaded = Signal(list)
    failed = Signal(str)
    finished = Signal()

    def __init__(
        self,
        repository: AuditLogRepository,
        *,
        limit: int,
        offset: int,
        status_filter: str,
    ) -> None:
        super().__init__()
        self._repository = repository
        self._limit = limit
        self._offset = offset
        self._status_filter = status_filter

    @Slot()
    def run(self) -> None:
        """Query AuditLogRepository cleanly on the worker thread."""
        try:
            records = self._repository.list_recent(
                limit=self._limit,
                offset=self._offset,
                status_filter=self._status_filter,
            )
            self.loaded.emit(list(records))
        except NexaError as exc:
            logger.warning("Audit activity load error: %s", exc)
            self.failed.emit("Unable to load activity records.")
        except Exception:  # noqa: BLE001
            logger.exception("Unexpected error loading activity records")
            self.failed.emit("Unable to load activity records safely.")
        finally:
            self.finished.emit()


class ActivityPanel(QWidget):
    """Read-only UI panel displaying sanitized automation audit logs off-thread."""

    def __init__(
        self,
        repository: AuditLogRepository,
        *,
        auto_load: bool = True,
        page_size: int = 50,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._repository = repository
        self._page_size = max(10, min(200, int(page_size)))
        self._page_offset = 0
        self._load_thread: QThread | None = None
        self._load_worker: AuditLoadWorker | None = None
        self._pending_refresh = False
        self._shut_down = False
        self._records: list[AuditLogRecord] = []

        self._build_ui()
        if auto_load:
            self.refresh()

    @property
    def is_loading(self) -> bool:
        """Return True while a background audit load worker is active."""
        return self._load_thread is not None

    @property
    def records(self) -> tuple[AuditLogRecord, ...]:
        """Return the currently displayed AuditLogRecord entries."""
        return tuple(self._records)

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        header_note = QLabel(
            "Automation Activity — read-only log of allowed, confirmed, "
            "cancelled, denied, blocked, and failed actions (sensitive inputs redacted).",
            self,
        )
        header_note.setObjectName("BrandSubtitle")
        header_note.setWordWrap(True)
        layout.addWidget(header_note)

        filter_row = QHBoxLayout()
        self.filter_combo = QComboBox(self)
        self.filter_combo.addItem("All", "all")
        self.filter_combo.addItem("Success", "success")
        self.filter_combo.addItem("Denied/Blocked", "denied_blocked")
        self.filter_combo.addItem("Failed", "failed")
        self.filter_combo.currentIndexChanged.connect(self._on_filter_changed)

        self.refresh_button = QPushButton("Refresh", self)
        self.refresh_button.clicked.connect(self.refresh)

        filter_row.addWidget(QLabel("Filter:", self))
        filter_row.addWidget(self.filter_combo, stretch=1)
        filter_row.addWidget(self.refresh_button)
        layout.addLayout(filter_row)

        self.activity_list = QListWidget(self)
        self.activity_list.setObjectName("Phase5List")
        layout.addWidget(self.activity_list, stretch=2)

        page_row = QHBoxLayout()
        self.list_info_label = QLabel("Activity log ready.", self)
        self.list_info_label.setObjectName("BrandSubtitle")
        self.prev_page_button = QPushButton("Prev", self)
        self.prev_page_button.setEnabled(False)
        self.prev_page_button.clicked.connect(self._on_prev_page)
        self.next_page_button = QPushButton("Next", self)
        self.next_page_button.setEnabled(False)
        self.next_page_button.clicked.connect(self._on_next_page)
        page_row.addWidget(self.list_info_label, stretch=1)
        page_row.addWidget(self.prev_page_button)
        page_row.addWidget(self.next_page_button)
        layout.addLayout(page_row)

        self.status_label = QLabel("", self)
        self.status_label.setObjectName("BrandSubtitle")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

    @Slot()
    def _on_filter_changed(self) -> None:
        self._page_offset = 0
        self.refresh()

    @Slot()
    def _on_prev_page(self) -> None:
        if self._page_offset > 0:
            self._page_offset = max(0, self._page_offset - self._page_size)
            self.refresh()

    @Slot()
    def _on_next_page(self) -> None:
        self._page_offset += self._page_size
        self.refresh()

    @Slot()
    def refresh(self) -> None:
        """Load recent sanitized audit entries on a background QThread."""
        if self._shut_down:
            return
        if self._load_thread is not None:
            self._pending_refresh = True
            return

        self._pending_refresh = False
        status_filter = str(self.filter_combo.currentData() or "all")
        self.status_label.setText("Loading activity...")
        self.refresh_button.setEnabled(False)

        thread = QThread(self)
        worker = AuditLoadWorker(
            self._repository,
            limit=self._page_size + 1,
            offset=self._page_offset,
            status_filter=status_filter,
        )
        worker.moveToThread(thread)

        thread.started.connect(worker.run)
        worker.loaded.connect(self._on_loaded)
        worker.failed.connect(self._on_load_failed)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(self._on_load_thread_finished)
        thread.finished.connect(thread.deleteLater)

        self._load_thread = thread
        self._load_worker = worker
        thread.start()

    @Slot(list)
    def _on_loaded(self, rows: list[Any]) -> None:
        if self._shut_down:
            return
        records = [item for item in rows if isinstance(item, AuditLogRecord)]
        has_next = len(records) > self._page_size
        page_rows = records[: self._page_size]
        self._records = page_rows

        self.activity_list.clear()
        for record in page_rows:
            item = QListWidgetItem(format_audit_display_text(record))
            item.setData(Qt.ItemDataRole.UserRole, record.id)
            self.activity_list.addItem(item)

        self.prev_page_button.setEnabled(self._page_offset > 0)
        self.next_page_button.setEnabled(has_next)
        if not page_rows and self._page_offset == 0:
            self.list_info_label.setText("No activity records match the selected filter.")
        else:
            self.list_info_label.setText(
                f"Showing {len(page_rows)} record(s) (offset {self._page_offset})."
            )
        self.status_label.setText("Activity up to date.")

    @Slot(str)
    def _on_load_failed(self, safe_message: str) -> None:
        if not self._shut_down:
            self.status_label.setText(safe_message)

    @Slot()
    def _on_load_thread_finished(self) -> None:
        self._clear_load_thread(self.sender() if isinstance(self.sender(), QThread) else None)

    @Slot()
    def _clear_load_thread(self, finished_thread: QThread | None = None) -> None:
        if finished_thread is None or self._load_thread is finished_thread:
            self._load_thread = None
            self._load_worker = None
            self.refresh_button.setEnabled(not self._shut_down)
            if self._pending_refresh and not self._shut_down:
                self._pending_refresh = False
                self.refresh()

    def shutdown(self) -> None:
        """Stop any running background load thread cleanly before closing."""
        self._shut_down = True
        self._pending_refresh = False
        thread = self._load_thread
        if thread is not None:
            try:
                if thread.isRunning():
                    thread.quit()
                    thread.wait(2000)
            except RuntimeError:
                pass
            self._load_thread = None
            self._load_worker = None

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        """Ensure background audit worker stops cleanly when widget closes."""
        self.shutdown()
        super().closeEvent(event)
