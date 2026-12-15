"""Shared UI turn helper orchestrating intent routing, Level 2 confirmation, and workers."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QThread, Signal, Slot
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QDialog, QWidget

from nexa.automation.intent_router import IntentKind, IntentRouteResult
from nexa.automation.models import ActionRequest, ActionResult, ActionTier, ExecutionStatus
from nexa.core.chat_controller import ChatController
from nexa.core.exceptions import AutomationError
from nexa.ui.automation_dialog import AutomationConfirmationDialog
from nexa.ui.companion.coordinator import CompanionCoordinator
from nexa.ui.workers import AutomationExecuteWorker, IntentRouteWorker

logger = logging.getLogger(__name__)


class ScreenshotCaptureBridge(QObject):
    """Captures the desktop safely on Qt's GUI thread even when invoked from a worker."""

    _capture_requested = Signal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._lock = threading.Lock()
        self._done = threading.Event()
        self._saved_path: Path | None = None
        self._error: str | None = None
        self._capture_requested.connect(
            self._on_capture_requested, Qt.ConnectionType.QueuedConnection
        )

    def capture_to_file(self, target_path: Path) -> Path:
        """Capture primary screen PNG to target_path safely from any thread."""
        if QThread.currentThread() == self.thread():
            return self._grab_and_save(target_path)

        with self._lock:
            self._done.clear()
            self._saved_path = None
            self._error = None
            self._capture_requested.emit(str(target_path))
            if not self._done.wait(timeout=5.0):
                raise AutomationError("Timed out waiting for desktop screenshot capture.")
            if self._error is not None:
                raise AutomationError(self._error)
            if self._saved_path is None:
                raise AutomationError("Screenshot capture produced no output file.")
            return self._saved_path

    @Slot(str)
    def _on_capture_requested(self, target_str: str) -> None:
        try:
            self._saved_path = self._grab_and_save(Path(target_str))
        except Exception as exc:  # noqa: BLE001
            self._error = str(exc)
        finally:
            self._done.set()

    @staticmethod
    def _grab_and_save(target_path: Path) -> Path:
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            raise AutomationError("No active display screen found for screenshot.")
        pixmap = screen.grabWindow(0)
        if pixmap.isNull():
            raise AutomationError("Desktop screenshot returned an empty image.")
        if not pixmap.save(str(target_path), "PNG"):
            raise AutomationError(f"Failed to save screenshot PNG to {target_path}.")
        return target_path


class AutomationTurnHelper(QObject):
    """Coordinates off-thread intent routing, Level 2 approval UI, and worker execution."""

    chat_fallback_requested = Signal(int)
    assistant_reply_ready = Signal(int, str, bool)
    turn_cancelled = Signal(int)
    turn_failed = Signal(int, str)
    status_changed = Signal(str)

    def __init__(
        self,
        controller: ChatController,
        coordinator: CompanionCoordinator | None = None,
        *,
        parent_widget: QWidget | None = None,
        confirm_callback: Callable[[ActionRequest, ActionTier], bool] | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._controller = controller
        self._coordinator = coordinator
        self._parent_widget = parent_widget
        self._confirm_callback = confirm_callback

        self._route_thread: QThread | None = None
        self._route_worker: IntentRouteWorker | None = None
        self._exec_thread: QThread | None = None
        self._exec_worker: AutomationExecuteWorker | None = None
        self._cancel_event: threading.Event | None = None
        self._shut_down = False

    def set_confirm_callback(
        self, callback: Callable[[ActionRequest, ActionTier], bool] | None
    ) -> None:
        """Override Level 2 confirmation prompt (primarily for automated tests)."""
        self._confirm_callback = callback

    @property
    def is_running(self) -> bool:
        """Return True while either intent routing or action execution is active."""
        return self._route_thread is not None or self._exec_thread is not None

    def start_turn(
        self,
        conversation_id: int,
        user_text: str,
        *,
        source: str = "text",
        cancel_event: threading.Event,
    ) -> None:
        """Start off-thread intent classification for a user message."""
        if self._shut_down:
            return
        self._cancel_event = cancel_event
        self.status_changed.emit("Analyzing request...")

        thread = QThread(self)
        worker = IntentRouteWorker(
            controller=self._controller,
            conversation_id=conversation_id,
            user_text=user_text,
            source=source,
            cancel_event=cancel_event,
        )
        worker.moveToThread(thread)

        thread.started.connect(worker.run)
        worker.routed.connect(self._on_routed)
        worker.cancelled.connect(self.turn_cancelled)
        worker.failed.connect(self._on_route_failed)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(lambda t=thread: self._clear_route_thread(t))
        thread.finished.connect(thread.deleteLater)

        self._route_thread = thread
        self._route_worker = worker
        thread.start()

    @Slot(int, object)
    def _on_routed(self, conversation_id: int, result: IntentRouteResult) -> None:
        if self._shut_down:
            return
        if self._cancel_event is not None and self._cancel_event.is_set():
            self.turn_cancelled.emit(conversation_id)
            return

        if self._coordinator is not None:
            self._coordinator.notify_intent_route(result)

        if result.kind == IntentKind.CHAT:
            self.chat_fallback_requested.emit(conversation_id)
            return

        if result.kind == IntentKind.CLARIFY:
            question = result.clarification_question or result.message
            self._controller.save_assistant_message(conversation_id, question)
            self.assistant_reply_ready.emit(conversation_id, question, False)
            return

        if result.kind == IntentKind.REJECTED or result.request is None:
            msg = result.error or result.message or "Action rejected by NEXA security policy."
            self._controller.save_assistant_message(conversation_id, msg)
            self.assistant_reply_ready.emit(conversation_id, msg, True)
            return

        request = result.request
        tier = result.tier or ActionTier.CONFIRM
        user_confirmed = False
        if result.requires_confirmation:
            if not self._ask_confirmation(request, tier):
                denied = self._controller.record_denied_action(request)
                self._controller.save_assistant_message(conversation_id, denied.message)
                self.assistant_reply_ready.emit(conversation_id, denied.message, False)
                return
            user_confirmed = True

        self._start_execute_worker(conversation_id, request, user_confirmed)

    def _ask_confirmation(self, request: ActionRequest, tier: ActionTier) -> bool:
        if self._confirm_callback is not None:
            return bool(self._confirm_callback(request, tier))
        dialog = AutomationConfirmationDialog(request, tier, parent=self._parent_widget)
        return dialog.exec() == QDialog.DialogCode.Accepted

    def _start_execute_worker(
        self,
        conversation_id: int,
        request: ActionRequest,
        user_confirmed: bool,
    ) -> None:
        if self._shut_down:
            return
        cancel_event = self._cancel_event or threading.Event()
        self._cancel_event = cancel_event
        self.status_changed.emit(f"Running {request.action_name}...")

        thread = QThread(self)
        worker = AutomationExecuteWorker(
            controller=self._controller,
            conversation_id=conversation_id,
            request=request,
            user_confirmed=user_confirmed,
            cancel_event=cancel_event,
        )
        worker.moveToThread(thread)

        thread.started.connect(worker.run)
        worker.completed.connect(self._on_action_completed)
        worker.failed.connect(self._on_exec_failed)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(lambda t=thread: self._clear_exec_thread(t))
        thread.finished.connect(thread.deleteLater)

        self._exec_thread = thread
        self._exec_worker = worker
        thread.start()

    @Slot(int, object)
    def _on_action_completed(self, conversation_id: int, result: ActionResult) -> None:
        if self._shut_down:
            return
        if result.execution_status == ExecutionStatus.CANCELLED:
            self.turn_cancelled.emit(conversation_id)
            return

        self._controller.save_assistant_message(conversation_id, result.message)
        if self._coordinator is not None:
            domain = result.data.get("phase5_domain") if isinstance(result.data, dict) else None
            if isinstance(domain, str) and domain:
                self._coordinator.notify_phase5_data_changed(domain)
            if result.execution_status in {ExecutionStatus.CLARIFY, ExecutionStatus.DUPLICATE}:
                self._coordinator.clarification_requested.emit(result.message)
        is_error = result.execution_status in {
            ExecutionStatus.FAILED,
            ExecutionStatus.REJECTED,
            ExecutionStatus.TIMEOUT,
        }
        self.assistant_reply_ready.emit(conversation_id, result.message, is_error)

    @Slot(int, str)
    def _on_route_failed(self, conversation_id: int, message: str) -> None:
        if not self._shut_down:
            self.turn_failed.emit(conversation_id, message)

    @Slot(int, str)
    def _on_exec_failed(self, conversation_id: int, message: str) -> None:
        if not self._shut_down:
            self.turn_failed.emit(conversation_id, message)

    @Slot()
    def _clear_route_thread(self, finished_thread: QThread | None = None) -> None:
        if finished_thread is None or self._route_thread is finished_thread:
            self._route_thread = None
            self._route_worker = None

    @Slot()
    def _clear_exec_thread(self, finished_thread: QThread | None = None) -> None:
        if finished_thread is None or self._exec_thread is finished_thread:
            self._exec_thread = None
            self._exec_worker = None

    def shutdown(self) -> None:
        """Stop active routing/execution threads cleanly on window close."""
        self._shut_down = True
        if self._cancel_event is not None:
            self._cancel_event.set()
        for thread in (self._route_thread, self._exec_thread):
            if thread is not None:
                try:
                    if thread.isRunning():
                        thread.quit()
                        thread.wait(3000)
                except RuntimeError:
                    pass
