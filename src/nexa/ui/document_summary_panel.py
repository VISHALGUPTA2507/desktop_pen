"""Local document summarization panel backed by AutomationCoordinator and SafeFileService."""

from __future__ import annotations

import logging
import threading
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, QThread, Signal, Slot
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from nexa.automation.models import ActionRequest, ExecutionStatus

if TYPE_CHECKING:
    from nexa.automation.coordinator import AutomationCoordinator

logger = logging.getLogger(__name__)

DOCUMENT_FILE_FILTER = "Supported Documents (*.txt *.md *.csv *.json);;All Files (*)"


class DocumentSummaryWorker(QObject):
    """Runs bounded document summarization off the Qt GUI thread."""

    completed = Signal(object)
    cancelled = Signal()
    failed = Signal(str)
    finished = Signal()

    def __init__(
        self,
        coordinator: AutomationCoordinator,
        path: str,
        *,
        focus: str = "",
        cancel_event: threading.Event | None = None,
    ) -> None:
        super().__init__()
        self._coordinator = coordinator
        self._path = path
        self._focus = focus
        self._cancel_event = cancel_event or threading.Event()

    @Slot()
    def run(self) -> None:
        """Execute summarize_document via AutomationCoordinator under timeout and audit logging."""
        try:
            params: dict[str, object] = {"path": self._path}
            if self._focus.strip():
                params["focus"] = self._focus.strip()
            request = ActionRequest(
                action_name="summarize_document",
                target=Path(self._path).name or "document",
                params=params,
                source="ui",
                action_id=uuid.uuid4().hex[:12],
            )
            result = self._coordinator.execute_request(
                request,
                user_confirmed=False,
                cancel_event=self._cancel_event,
            )
            if self._cancel_event.is_set() or result.execution_status == ExecutionStatus.CANCELLED:
                self.cancelled.emit()
                return
            self.completed.emit(result)
        except InterruptedError:
            self.cancelled.emit()
        except Exception as exc:  # noqa: BLE001
            logger.exception("Unexpected error in DocumentSummaryWorker: %s", exc)
            self.failed.emit("Document summarization failed unexpectedly.")
        finally:
            self.finished.emit()


class DocumentSummaryPanel(QWidget):
    """Dedicated tab for local .txt, .md, .csv, and .json document summarization."""

    audit_data_changed = Signal()

    def __init__(
        self,
        coordinator: AutomationCoordinator,
        *,
        browse_callback: Callable[[], str | None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._coordinator = coordinator
        self._browse_callback = browse_callback
        self._selected_path: str | None = None
        self._worker_thread: QThread | None = None
        self._worker: DocumentSummaryWorker | None = None
        self._cancel_event: threading.Event | None = None
        self._shut_down = False
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(10)

        header = QLabel("Document Summarizer (.txt, .md, .csv, .json)", self)
        header.setObjectName("BrandTitle")
        layout.addWidget(header)

        subtitle = QLabel(
            "Summarizes approved local text documents directly via Ollama. "
            "Document contents are treated strictly as untrusted text and never execute actions.",
            self,
        )
        subtitle.setObjectName("BrandSubtitle")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)

        file_row = QHBoxLayout()
        file_row.setSpacing(8)
        self.browse_button = QPushButton("Browse Document...", self)
        self.browse_button.clicked.connect(self._on_browse_clicked)
        self.file_name_label = QLabel("No document selected.", self)
        self.file_name_label.setObjectName("BrandSubtitle")
        self.file_name_label.setWordWrap(False)
        file_row.addWidget(self.browse_button)
        file_row.addWidget(self.file_name_label, stretch=1)
        layout.addLayout(file_row)

        controls_row = QHBoxLayout()
        controls_row.setSpacing(8)
        self.focus_input = QLineEdit(self)
        self.focus_input.setPlaceholderText(
            "Optional focus (e.g. key decisions, action items, milestones)..."
        )
        self.focus_input.setMaxLength(200)
        self.summarize_button = QPushButton("Summarize", self)
        self.summarize_button.setObjectName("PrimaryButton")
        self.summarize_button.setEnabled(False)
        self.summarize_button.clicked.connect(self.start_summarization)

        self.cancel_button = QPushButton("Cancel", self)
        self.cancel_button.setObjectName("DangerButton")
        self.cancel_button.hide()
        self.cancel_button.clicked.connect(self.cancel_summarization)

        controls_row.addWidget(self.focus_input, stretch=1)
        controls_row.addWidget(self.summarize_button)
        controls_row.addWidget(self.cancel_button)
        layout.addLayout(controls_row)

        self.loading_bar = QProgressBar(self)
        self.loading_bar.setRange(0, 0)
        self.loading_bar.setFixedHeight(4)
        self.loading_bar.setTextVisible(False)
        self.loading_bar.hide()
        layout.addWidget(self.loading_bar)

        self.status_label = QLabel(
            "Select an approved .txt, .md, .csv, or .json document to summarize.",
            self,
        )
        self.status_label.setObjectName("BrandSubtitle")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        self.summary_output = QPlainTextEdit(self)
        self.summary_output.setReadOnly(True)
        self.summary_output.setPlaceholderText("Your local document summary will appear here...")
        layout.addWidget(self.summary_output, stretch=1)

    @property
    def is_busy(self) -> bool:
        """Return whether a document summarization job is currently running."""
        return self._worker_thread is not None

    @property
    def selected_path(self) -> str | None:
        """Return the currently selected document path, if any."""
        return self._selected_path

    def set_selected_file(self, file_path: str | None) -> None:
        """Set the selected document path safely and update UI labels."""
        clean = (file_path or "").strip()
        if not clean:
            self._selected_path = None
            self.file_name_label.setText("No document selected.")
            self.summarize_button.setEnabled(False)
            return
        self._selected_path = clean
        leaf = Path(clean).name or clean
        self.file_name_label.setText(f"Selected: {leaf}")
        self.summarize_button.setEnabled(not self.is_busy)
        self.status_label.setText(f"Ready to summarize '{leaf}'.")

    @Slot()
    def _on_browse_clicked(self) -> None:
        if self.is_busy:
            return
        if self._browse_callback is not None:
            chosen = self._browse_callback()
        else:
            start_dir = ""
            roots = getattr(self._coordinator.file_service, "_approved_roots", ())
            if roots:
                start_dir = str(roots[0])
            chosen, _ = QFileDialog.getOpenFileName(
                self,
                "Select Local Document",
                start_dir,
                DOCUMENT_FILE_FILTER,
            )
        if chosen and chosen.strip():
            self.set_selected_file(chosen.strip())

    def _set_busy(self, busy: bool) -> None:
        self.browse_button.setEnabled(not busy)
        self.focus_input.setEnabled(not busy)
        self.summarize_button.setEnabled((not busy) and bool(self._selected_path))
        self.cancel_button.setVisible(busy)
        self.cancel_button.setEnabled(busy)
        self.loading_bar.setVisible(busy)

    @Slot()
    def start_summarization(self) -> None:
        """Start document summarization in a background QThread."""
        if self._worker_thread is not None or self._shut_down:
            return
        if not self._selected_path:
            self.status_label.setText("Please select a document first.")
            return

        leaf = Path(self._selected_path).name or "document"
        self.summary_output.clear()
        self.status_label.setText(f"Summarizing '{leaf}' with local AI...")
        cancel_event = threading.Event()
        self._cancel_event = cancel_event
        self._set_busy(True)

        thread = QThread(self)
        worker = DocumentSummaryWorker(
            self._coordinator,
            self._selected_path,
            focus=self.focus_input.text(),
            cancel_event=cancel_event,
        )
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.completed.connect(self._on_completed)
        worker.cancelled.connect(self._on_cancelled)
        worker.failed.connect(self._on_failed)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(lambda t=thread: self._clear_thread(t))
        thread.finished.connect(thread.deleteLater)

        self._worker_thread = thread
        self._worker = worker
        thread.start()

    @Slot()
    def cancel_summarization(self) -> None:
        """Cancel active document summarization cleanly."""
        if self._cancel_event is not None:
            self._cancel_event.set()
            self.status_label.setText("Cancelling document summary...")
            self.cancel_button.setEnabled(False)

    @Slot(object)
    def _on_completed(self, result: object) -> None:
        if self._shut_down:
            return
        self._set_busy(False)
        status = getattr(result, "execution_status", None)
        data = getattr(result, "data", {}) or {}
        message = str(getattr(result, "message", "") or "")

        if status == ExecutionStatus.SUCCESS:
            summary_text = str(data.get("summary") or "").strip()
            display_text = summary_text or message
            self.summary_output.setPlainText(display_text)
            doc_name = str(data.get("name") or Path(self._selected_path or "").name or "document")
            if summary_text:
                self.status_label.setText(f"Summary ready for '{doc_name}'.")
            else:
                self.status_label.setText(message or f"No readable text found in '{doc_name}'.")
        else:
            self.status_label.setText(message or "Document summarization could not complete.")
        self.audit_data_changed.emit()

    @Slot()
    def _on_cancelled(self) -> None:
        if self._shut_down:
            return
        self._set_busy(False)
        self.status_label.setText("Document summarization cancelled.")
        self.audit_data_changed.emit()

    @Slot(str)
    def _on_failed(self, error_text: str) -> None:
        if self._shut_down:
            return
        self._set_busy(False)
        self.status_label.setText(error_text or "Document summarization failed.")
        self.audit_data_changed.emit()

    @Slot()
    def _clear_thread(self, finished_thread: QThread | None = None) -> None:
        if finished_thread is None or self._worker_thread is finished_thread:
            self._worker_thread = None
            self._worker = None
            self._cancel_event = None
            if not self._shut_down:
                self._set_busy(False)

    def shutdown(self) -> None:
        """Stop active summarization worker cleanly on application exit."""
        self._shut_down = True
        if self._cancel_event is not None:
            self._cancel_event.set()
        thread = self._worker_thread
        if thread is not None:
            try:
                if thread.isRunning():
                    thread.quit()
                    thread.wait(3000)
            except RuntimeError:
                pass
            self._worker_thread = None
            self._worker = None

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        self.shutdown()
        super().closeEvent(event)
