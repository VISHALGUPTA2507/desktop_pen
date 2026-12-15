"""Lightweight PySide6 management panels for Personal Memory, Tasks, and Reminders."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime

from PySide6.QtCore import Qt, Signal, Slot
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from nexa.core.exceptions import NexaError
from nexa.memory.service import VALID_MEMORY_CATEGORIES, MemoryService
from nexa.reminders.service import ReminderService
from nexa.storage.models import MemoryRecord, ReminderRecord, TaskRecord
from nexa.tasks.datetime_parser import resolve_timezone
from nexa.tasks.service import UNSET, VALID_TASK_PRIORITIES, TaskService


def _ask_confirmation(
    parent: QWidget,
    title: str,
    prompt: str,
    confirm_callback: Callable[[str, str], bool] | None = None,
) -> bool:
    if confirm_callback is not None:
        return bool(confirm_callback(title, prompt))
    answer = QMessageBox.question(
        parent,
        title,
        prompt,
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        QMessageBox.StandardButton.No,
    )
    return answer == QMessageBox.StandardButton.Yes


def _fmt_local_timestamp(utc_iso: str | None) -> str:
    if not utc_iso:
        return "-"
    try:
        dt = datetime.fromisoformat(utc_iso.replace("Z", "+00:00"))
        return dt.astimezone(resolve_timezone(None)).strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return utc_iso


class MemoryPanel(QWidget):
    """Manage explicitly approved personal memories and inspect active context usage."""

    memories_changed = Signal()

    def __init__(
        self,
        service: MemoryService,
        *,
        confirm_callback: Callable[[str, str], bool] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._service = service
        self._confirm_callback = confirm_callback
        self._records_by_id: dict[int, MemoryRecord] = {}
        self._page_size = 50
        self._page_offset = 0
        self._build_ui()
        self.refresh()

    def set_confirm_callback(self, callback: Callable[[str, str], bool] | None) -> None:
        """Override confirmation prompt cleanly in automated tests."""
        self._confirm_callback = callback

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        header_note = QLabel(
            "Saved Personal Memories — explicit user consent required; "
            "ordinary chat is never auto-saved.",
            self,
        )
        header_note.setObjectName("BrandSubtitle")
        header_note.setWordWrap(True)
        layout.addWidget(header_note)

        filter_row = QHBoxLayout()
        self.search_input = QLineEdit(self)
        self.search_input.setPlaceholderText("Search memories by keyword...")
        self.search_input.returnPressed.connect(self._on_filter_changed)

        self.category_filter = QComboBox(self)
        self.category_filter.addItem("All categories", None)
        for cat in sorted(VALID_MEMORY_CATEGORIES):
            self.category_filter.addItem(cat.capitalize(), cat)
        self.category_filter.currentIndexChanged.connect(self._on_filter_changed)

        self.refresh_button = QPushButton("Search / Refresh", self)
        self.refresh_button.clicked.connect(self.refresh)

        filter_row.addWidget(self.search_input, stretch=1)
        filter_row.addWidget(self.category_filter)
        filter_row.addWidget(self.refresh_button)
        layout.addLayout(filter_row)

        self.memory_list = QListWidget(self)
        self.memory_list.setObjectName("Phase5List")
        self.memory_list.currentItemChanged.connect(self._on_selection_changed)
        layout.addWidget(self.memory_list, stretch=2)

        page_row = QHBoxLayout()
        self.list_info_label = QLabel("", self)
        self.list_info_label.setObjectName("BrandSubtitle")
        self.prev_page_button = QPushButton("Prev", self)
        self.prev_page_button.clicked.connect(self._on_prev_page)
        self.next_page_button = QPushButton("Next", self)
        self.next_page_button.clicked.connect(self._on_next_page)
        page_row.addWidget(self.list_info_label, stretch=1)
        page_row.addWidget(self.prev_page_button)
        page_row.addWidget(self.next_page_button)
        layout.addLayout(page_row)

        context_box = QFrame(self)
        context_box.setObjectName("PanelCard")
        ctx_layout = QVBoxLayout(context_box)
        ctx_layout.setContentsMargins(10, 8, 10, 8)
        ctx_layout.setSpacing(4)
        ctx_title = QLabel("Memories Recently Used as Chat Context (<=800 chars cap)", context_box)
        ctx_title.setObjectName("ChatTitleLabel")
        self.context_summary_label = QLabel("No memories used in chat context yet.", context_box)
        self.context_summary_label.setObjectName("BrandSubtitle")
        self.context_summary_label.setWordWrap(True)
        ctx_layout.addWidget(ctx_title)
        ctx_layout.addWidget(self.context_summary_label)
        layout.addWidget(context_box)

        editor = QFrame(self)
        editor.setObjectName("PanelCard")
        ed_layout = QVBoxLayout(editor)
        ed_layout.setContentsMargins(10, 10, 10, 10)
        ed_layout.setSpacing(8)

        row1 = QHBoxLayout()
        self.key_input = QLineEdit(editor)
        self.key_input.setPlaceholderText("Optional key (e.g. preference.editor)")
        self.edit_category_combo = QComboBox(editor)
        for cat in sorted(VALID_MEMORY_CATEGORIES):
            self.edit_category_combo.addItem(cat.capitalize(), cat)
        row1.addWidget(self.key_input, stretch=1)
        row1.addWidget(self.edit_category_combo)
        ed_layout.addLayout(row1)

        self.content_input = QLineEdit(editor)
        self.content_input.setPlaceholderText(
            "Memory text (secrets, passwords, PINs, API keys are blocked)..."
        )
        ed_layout.addWidget(self.content_input)

        btn_row = QHBoxLayout()
        self.save_button = QPushButton("Save New (Approved)", editor)
        self.save_button.setObjectName("PrimaryButton")
        self.save_button.clicked.connect(self.on_save_clicked)

        self.update_button = QPushButton("Update Selected", editor)
        self.update_button.clicked.connect(self.on_update_clicked)

        self.forget_button = QPushButton("Forget Selected", editor)
        self.forget_button.setObjectName("DangerButton")
        self.forget_button.clicked.connect(self.on_forget_clicked)

        btn_row.addWidget(self.save_button)
        btn_row.addWidget(self.update_button)
        btn_row.addWidget(self.forget_button)
        btn_row.addStretch(1)
        ed_layout.addLayout(btn_row)
        layout.addWidget(editor)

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
        self._page_offset = max(0, self._page_offset - self._page_size)
        self.refresh()

    @Slot()
    def _on_next_page(self) -> None:
        self._page_offset += self._page_size
        self.refresh()

    @Slot()
    def refresh(self) -> None:
        """Reload filtered memories and context-usage summary from SQLite."""
        query = self.search_input.text().strip()
        category = self.category_filter.currentData()
        try:
            records = (
                self._service.search_memories(query, category=category, limit=self._page_size)
                if query
                else self._service.list_memories(
                    category=category, limit=self._page_size, offset=self._page_offset
                )
            )
            all_recs = self._service.list_memories(limit=self._page_size)
        except NexaError as exc:
            self.status_label.setText(f"Error loading memories: {exc}")
            return

        self.memory_list.clear()
        self._records_by_id.clear()
        for rec in records:
            self._records_by_id[rec.id] = rec
            used_txt = _fmt_local_timestamp(rec.last_used_at)
            label = f"[{rec.category}] {rec.memory_key}: {rec.content}  (used: {used_txt})"
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, rec.id)
            self.memory_list.addItem(item)

        page_num = (self._page_offset // self._page_size) + 1
        if not records:
            self.list_info_label.setText("No saved memories match the current filter.")
        elif query:
            self.list_info_label.setText(
                f"Showing {len(records)} matching memories (max {self._page_size})."
            )
        else:
            self.list_info_label.setText(
                f"Showing {len(records)} memories (page {page_num}, max {self._page_size}/page)."
            )
        self.prev_page_button.setEnabled(not query and self._page_offset > 0)
        self.next_page_button.setEnabled(not query and len(records) >= self._page_size)

        used_recs = sorted(
            (r for r in all_recs if r.last_used_at),
            key=lambda r: r.last_used_at or "",
            reverse=True,
        )[:5]
        if used_recs:
            summary_lines = [
                (
                    f"- [{r.category}] {r.memory_key}: {r.content} "
                    f"({_fmt_local_timestamp(r.last_used_at)})"
                )
                for r in used_recs
            ]
            self.context_summary_label.setText("\n".join(summary_lines))
        else:
            self.context_summary_label.setText("No memories used in chat context yet.")

    @Slot(QListWidgetItem, QListWidgetItem)
    def _on_selection_changed(
        self, current: QListWidgetItem | None, _previous: QListWidgetItem | None
    ) -> None:
        if current is None:
            return
        rec = self._records_by_id.get(int(current.data(Qt.ItemDataRole.UserRole)))
        if rec is None:
            return
        self.key_input.setText(rec.memory_key)
        self.content_input.setText(rec.content)
        idx = self.edit_category_combo.findData(rec.category)
        if idx >= 0:
            self.edit_category_combo.setCurrentIndex(idx)

    @Slot()
    def on_save_clicked(self) -> None:
        """Explicitly store a new approved memory via MemoryService."""
        content = self.content_input.text().strip()
        key = self.key_input.text().strip() or None
        category = str(self.edit_category_combo.currentData() or "fact")
        try:
            outcome = self._service.remember_memory(
                content,
                category=category,
                memory_key=key,
                source="ui",
                explicit_user_consent=True,
            )
            if outcome.status == "clarify":
                replace = _ask_confirmation(
                    self,
                    "Memory Conflict",
                    f"{outcome.message}\n\nReplace the existing memory?",
                    self._confirm_callback,
                )
                if not replace:
                    self.status_label.setText("Cancelled conflicting memory save.")
                    return
                outcome = self._service.remember_memory(
                    content,
                    category=category,
                    memory_key=key,
                    source="ui",
                    explicit_user_consent=True,
                    overwrite_on_conflict=True,
                )
            self.status_label.setText(outcome.message)
            self.refresh()
            self.memories_changed.emit()
        except NexaError as exc:
            self.status_label.setText(f"Blocked: {exc}")

    @Slot()
    def on_update_clicked(self) -> None:
        """Update the selected memory explicitly."""
        current = self.memory_list.currentItem()
        if current is None:
            self.status_label.setText("Select a memory item first to update.")
            return
        mem_id = int(current.data(Qt.ItemDataRole.UserRole))
        category = str(self.edit_category_combo.currentData() or "fact")
        try:
            updated = self._service.update_memory(
                memory_id=mem_id,
                content=self.content_input.text().strip(),
                category=category,
                explicit_user_consent=True,
            )
            if updated is None:
                self.status_label.setText("Selected memory no longer exists.")
            else:
                self.status_label.setText(f"Updated memory '{updated.memory_key}'.")
            self.refresh()
            self.memories_changed.emit()
        except NexaError as exc:
            self.status_label.setText(f"Error: {exc}")

    @Slot()
    def on_forget_clicked(self) -> None:
        """Confirm and delete the selected memory."""
        current = self.memory_list.currentItem()
        if current is None:
            self.status_label.setText("Select a memory item first to forget.")
            return
        mem_id = int(current.data(Qt.ItemDataRole.UserRole))
        rec = self._records_by_id.get(mem_id)
        label = rec.memory_key if rec is not None else str(mem_id)
        if not _ask_confirmation(
            self,
            "Confirm Forget Memory",
            f"Forget saved memory '{label}' permanently?",
            self._confirm_callback,
        ):
            self.status_label.setText("Forget memory cancelled.")
            return
        try:
            outcome = self._service.forget_memory(mem_id, user_confirmed=True)
            self.status_label.setText(outcome.message)
            self.refresh()
            self.memories_changed.emit()
        except NexaError as exc:
            self.status_label.setText(f"Error forgetting memory: {exc}")


class TasksPanel(QWidget):
    """Lightweight UI panel to create, search, filter, update, complete, and delete tasks."""

    tasks_changed = Signal()

    def __init__(
        self,
        service: TaskService,
        *,
        confirm_callback: Callable[[str, str], bool] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._service = service
        self._confirm_callback = confirm_callback
        self._tasks_by_id: dict[int, TaskRecord] = {}
        self._page_size = 50
        self._page_offset = 0
        self._selected_task_id: int | None = None
        self._selected_original_due: str | None = None
        self._build_ui()
        self.refresh()

    def set_confirm_callback(self, callback: Callable[[str, str], bool] | None) -> None:
        """Override confirmation dialog cleanly in automated tests."""
        self._confirm_callback = callback

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        filter_row = QHBoxLayout()
        self.search_input = QLineEdit(self)
        self.search_input.setPlaceholderText("Search tasks by title or notes...")
        self.search_input.returnPressed.connect(self._on_filter_changed)

        self.status_filter = QComboBox(self)
        self.status_filter.addItem("All statuses", "all")
        self.status_filter.addItem("Pending", "pending")
        self.status_filter.addItem("In Progress", "in_progress")
        self.status_filter.addItem("Overdue", "overdue")
        self.status_filter.addItem("Completed", "completed")
        self.status_filter.addItem("Cancelled", "cancelled")
        self.status_filter.currentIndexChanged.connect(self._on_filter_changed)

        self.priority_filter = QComboBox(self)
        self.priority_filter.addItem("All priorities", None)
        for prio in ("urgent", "high", "medium", "low"):
            self.priority_filter.addItem(prio.capitalize(), prio)
        self.priority_filter.currentIndexChanged.connect(self._on_filter_changed)

        self.refresh_button = QPushButton("Refresh", self)
        self.refresh_button.clicked.connect(self.refresh)

        filter_row.addWidget(self.search_input, stretch=1)
        filter_row.addWidget(self.status_filter)
        filter_row.addWidget(self.priority_filter)
        filter_row.addWidget(self.refresh_button)
        layout.addLayout(filter_row)

        self.task_list = QListWidget(self)
        self.task_list.setObjectName("Phase5List")
        self.task_list.currentItemChanged.connect(self._on_selection_changed)
        layout.addWidget(self.task_list, stretch=2)

        page_row = QHBoxLayout()
        self.list_info_label = QLabel("", self)
        self.list_info_label.setObjectName("BrandSubtitle")
        self.prev_page_button = QPushButton("Prev", self)
        self.prev_page_button.clicked.connect(self._on_prev_page)
        self.next_page_button = QPushButton("Next", self)
        self.next_page_button.clicked.connect(self._on_next_page)
        page_row.addWidget(self.list_info_label, stretch=1)
        page_row.addWidget(self.prev_page_button)
        page_row.addWidget(self.next_page_button)
        layout.addLayout(page_row)

        form = QFrame(self)
        form.setObjectName("PanelCard")
        form_layout = QVBoxLayout(form)
        form_layout.setContentsMargins(10, 10, 10, 10)
        form_layout.setSpacing(8)

        row1 = QHBoxLayout()
        self.title_input = QLineEdit(form)
        self.title_input.setPlaceholderText("Task title...")
        self.priority_combo = QComboBox(form)
        for prio in ("low", "medium", "high", "urgent"):
            if prio in VALID_TASK_PRIORITIES:
                self.priority_combo.addItem(prio.capitalize(), prio)
        self.priority_combo.setCurrentIndex(1)  # medium
        self.due_input = QLineEdit(form)
        self.due_input.setPlaceholderText("Due date (e.g. tomorrow at 6 PM)")
        row1.addWidget(self.title_input, stretch=2)
        row1.addWidget(self.priority_combo)
        row1.addWidget(self.due_input, stretch=1)
        form_layout.addLayout(row1)

        self.description_input = QLineEdit(form)
        self.description_input.setPlaceholderText("Optional task description...")
        form_layout.addWidget(self.description_input)

        btn_row = QHBoxLayout()
        self.create_button = QPushButton("+ Add Task", form)
        self.create_button.setObjectName("PrimaryButton")
        self.create_button.clicked.connect(self.on_create_clicked)

        self.update_button = QPushButton("Update Selected", form)
        self.update_button.clicked.connect(self.on_update_clicked)

        self.complete_button = QPushButton("Complete", form)
        self.complete_button.clicked.connect(self.on_complete_clicked)

        self.cancel_button = QPushButton("Cancel Task", form)
        self.cancel_button.setObjectName("DangerButton")
        self.cancel_button.clicked.connect(self.on_cancel_clicked)

        self.delete_button = QPushButton("Delete", form)
        self.delete_button.setObjectName("DangerButton")
        self.delete_button.clicked.connect(self.on_delete_clicked)

        btn_row.addWidget(self.create_button)
        btn_row.addWidget(self.update_button)
        btn_row.addWidget(self.complete_button)
        btn_row.addWidget(self.cancel_button)
        btn_row.addWidget(self.delete_button)
        btn_row.addStretch(1)
        form_layout.addLayout(btn_row)
        layout.addWidget(form)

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
        self._page_offset = max(0, self._page_offset - self._page_size)
        self.refresh()

    @Slot()
    def _on_next_page(self) -> None:
        self._page_offset += self._page_size
        self.refresh()

    @Slot()
    def refresh(self) -> None:
        """Reload filtered tasks from SQLite via TaskService."""
        query = self.search_input.text().strip()
        status_mode = str(self.status_filter.currentData() or "all")
        priority = self.priority_filter.currentData()

        try:
            if query:
                status_arg = status_mode if status_mode not in {"all", "overdue"} else None
                tasks = self._service.search_tasks(
                    query, status=status_arg, priority=priority, limit=self._page_size
                )
            elif status_mode == "overdue":
                tasks = self._service.list_tasks(
                    priority=priority,
                    overdue_only=True,
                    limit=self._page_size,
                    offset=self._page_offset,
                )
            elif status_mode == "all":
                tasks = self._service.list_tasks(
                    priority=priority, limit=self._page_size, offset=self._page_offset
                )
            else:
                tasks = self._service.list_tasks(
                    status=status_mode,
                    priority=priority,
                    limit=self._page_size,
                    offset=self._page_offset,
                )
        except NexaError as exc:
            self.status_label.setText(f"Error loading tasks: {exc}")
            return

        self.task_list.clear()
        self._tasks_by_id.clear()
        self._selected_task_id = None
        self._selected_original_due = None
        for task in tasks:
            self._tasks_by_id[task.id] = task
            due_str = _fmt_local_timestamp(task.due_at)
            desc_part = f" — {task.description}" if task.description else ""
            text = (
                f"[{task.priority.upper()}] #{task.id} {task.title} "
                f"({task.status} | due: {due_str}){desc_part}"
            )
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, task.id)
            self.task_list.addItem(item)

        page_num = (self._page_offset // self._page_size) + 1
        if not tasks:
            self.list_info_label.setText("No tasks match the current filter.")
        elif query:
            self.list_info_label.setText(
                f"Showing {len(tasks)} matching tasks (max {self._page_size})."
            )
        else:
            self.list_info_label.setText(
                f"Showing {len(tasks)} tasks (page {page_num}, max {self._page_size}/page)."
            )
        self.prev_page_button.setEnabled(not query and self._page_offset > 0)
        self.next_page_button.setEnabled(not query and len(tasks) >= self._page_size)

    @Slot(QListWidgetItem, QListWidgetItem)
    def _on_selection_changed(
        self, current: QListWidgetItem | None, _previous: QListWidgetItem | None
    ) -> None:
        if current is None:
            self._selected_task_id = None
            self._selected_original_due = None
            return
        task = self._tasks_by_id.get(int(current.data(Qt.ItemDataRole.UserRole)))
        if task is None:
            return
        self._selected_task_id = task.id
        self._selected_original_due = task.due_at or ""
        self.title_input.setText(task.title)
        self.description_input.setText(task.description)
        self.due_input.setText(self._selected_original_due)
        idx = self.priority_combo.findData(task.priority)
        if idx >= 0:
            self.priority_combo.setCurrentIndex(idx)

    @Slot()
    def on_create_clicked(self) -> None:
        """Create a new task via TaskService."""
        due_text = self.due_input.text().strip() or None
        priority = str(self.priority_combo.currentData() or "medium")
        try:
            outcome = self._service.create_task(
                self.title_input.text(),
                description=self.description_input.text(),
                priority=priority,
                due_at=due_text,
            )
            if outcome.status == "duplicate":
                create_anyway = _ask_confirmation(
                    self,
                    "Duplicate Task",
                    f"{outcome.message}\n\nCreate a duplicate task anyway?",
                    self._confirm_callback,
                )
                if not create_anyway:
                    self.status_label.setText("Duplicate task creation cancelled.")
                    return
                outcome = self._service.create_task(
                    self.title_input.text(),
                    description=self.description_input.text(),
                    priority=priority,
                    due_at=due_text,
                    allow_duplicate=True,
                )
            self.status_label.setText(outcome.message)
            if outcome.status == "created":
                self.title_input.clear()
                self.description_input.clear()
                self.due_input.clear()
            self.refresh()
            self.tasks_changed.emit()
        except NexaError as exc:
            self.status_label.setText(f"Validation error: {exc}")

    @Slot()
    def on_update_clicked(self) -> None:
        """Update selected task fields via TaskService without rejecting unchanged overdue dates."""
        current = self.task_list.currentItem()
        if current is None:
            self.status_label.setText("Select a task first to update.")
            return
        task_id = int(current.data(Qt.ItemDataRole.UserRole))
        due_text = self.due_input.text().strip()
        if task_id == self._selected_task_id and due_text == (self._selected_original_due or ""):
            due_arg: object = UNSET
        elif not due_text:
            due_arg = None
        else:
            due_arg = due_text
        priority = str(self.priority_combo.currentData() or "medium")
        try:
            outcome = self._service.update_task(
                task_id,
                title=self.title_input.text(),
                description=self.description_input.text(),
                priority=priority,
                due_at=due_arg,
            )
            self.status_label.setText(outcome.message)
            self.refresh()
            self.tasks_changed.emit()
        except NexaError as exc:
            self.status_label.setText(f"Error updating task: {exc}")

    @Slot()
    def on_complete_clicked(self) -> None:
        """Mark the selected task completed."""
        current = self.task_list.currentItem()
        if current is None:
            self.status_label.setText("Select a task first to complete.")
            return
        task_id = int(current.data(Qt.ItemDataRole.UserRole))
        try:
            outcome = self._service.complete_task(task_id)
            self.status_label.setText(outcome.message)
            self.refresh()
            self.tasks_changed.emit()
        except NexaError as exc:
            self.status_label.setText(f"Cannot complete: {exc}")

    @Slot()
    def on_cancel_clicked(self) -> None:
        """Cancel the selected task after confirmation."""
        current = self.task_list.currentItem()
        if current is None:
            self.status_label.setText("Select a task first to cancel.")
            return
        task_id = int(current.data(Qt.ItemDataRole.UserRole))
        task = self._tasks_by_id.get(task_id)
        name = task.title if task else f"#{task_id}"
        if not _ask_confirmation(
            self,
            "Confirm Cancel Task",
            f"Cancel task '{name}'?",
            self._confirm_callback,
        ):
            self.status_label.setText("Task cancellation aborted.")
            return
        try:
            outcome = self._service.cancel_task(task_id, user_confirmed=True)
            self.status_label.setText(outcome.message)
            self.refresh()
            self.tasks_changed.emit()
        except NexaError as exc:
            self.status_label.setText(f"Error cancelling task: {exc}")

    @Slot()
    def on_delete_clicked(self) -> None:
        """Permanently delete the selected task after confirmation."""
        current = self.task_list.currentItem()
        if current is None:
            self.status_label.setText("Select a task first to delete.")
            return
        task_id = int(current.data(Qt.ItemDataRole.UserRole))
        task = self._tasks_by_id.get(task_id)
        name = task.title if task else f"#{task_id}"
        if not _ask_confirmation(
            self,
            "Confirm Delete Task",
            f"Permanently delete task '{name}'?",
            self._confirm_callback,
        ):
            self.status_label.setText("Task deletion cancelled.")
            return
        try:
            outcome = self._service.delete_task(task_id, user_confirmed=True)
            self.status_label.setText(outcome.message)
            self.refresh()
            self.tasks_changed.emit()
        except NexaError as exc:
            self.status_label.setText(f"Error deleting task: {exc}")


class RemindersPanel(QWidget):
    """Lightweight UI panel to create, view, snooze, complete, cancel, and delete reminders."""

    reminders_changed = Signal()

    def __init__(
        self,
        service: ReminderService,
        *,
        task_service: TaskService | None = None,
        confirm_callback: Callable[[str, str], bool] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._service = service
        self._task_service = task_service
        self._confirm_callback = confirm_callback
        self._reminders_by_id: dict[int, ReminderRecord] = {}
        self._page_size = 50
        self._page_offset = 0
        self._build_ui()
        self.refresh()

    def set_confirm_callback(self, callback: Callable[[str, str], bool] | None) -> None:
        """Override confirmation dialog cleanly in automated tests."""
        self._confirm_callback = callback

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        filter_row = QHBoxLayout()
        self.filter_combo = QComboBox(self)
        self.filter_combo.addItem("All reminders", "all")
        self.filter_combo.addItem("Upcoming (Scheduled/Snoozed)", "upcoming")
        self.filter_combo.addItem("Triggered", "notified")
        self.filter_combo.addItem("Completed", "completed")
        self.filter_combo.addItem("Cancelled / Dismissed", "dismissed")
        self.filter_combo.currentIndexChanged.connect(self._on_filter_changed)

        self.refresh_button = QPushButton("Refresh", self)
        self.refresh_button.clicked.connect(self.refresh)

        filter_row.addWidget(QLabel("Filter:", self))
        filter_row.addWidget(self.filter_combo, stretch=1)
        filter_row.addWidget(self.refresh_button)
        layout.addLayout(filter_row)

        self.reminder_list = QListWidget(self)
        self.reminder_list.setObjectName("Phase5List")
        layout.addWidget(self.reminder_list, stretch=2)

        page_row = QHBoxLayout()
        self.list_info_label = QLabel("", self)
        self.list_info_label.setObjectName("BrandSubtitle")
        self.prev_page_button = QPushButton("Prev", self)
        self.prev_page_button.clicked.connect(self._on_prev_page)
        self.next_page_button = QPushButton("Next", self)
        self.next_page_button.clicked.connect(self._on_next_page)
        page_row.addWidget(self.list_info_label, stretch=1)
        page_row.addWidget(self.prev_page_button)
        page_row.addWidget(self.next_page_button)
        layout.addLayout(page_row)

        form = QFrame(self)
        form.setObjectName("PanelCard")
        form_layout = QVBoxLayout(form)
        form_layout.setContentsMargins(10, 10, 10, 10)
        form_layout.setSpacing(8)

        row1 = QHBoxLayout()
        self.title_input = QLineEdit(form)
        self.title_input.setPlaceholderText("Reminder title...")
        self.remind_at_input = QLineEdit(form)
        self.remind_at_input.setPlaceholderText("When (e.g. tomorrow at 5 PM or in 30 minutes)")
        row1.addWidget(self.title_input, stretch=2)
        row1.addWidget(self.remind_at_input, stretch=1)
        form_layout.addLayout(row1)

        row2 = QHBoxLayout()
        self.message_input = QLineEdit(form)
        self.message_input.setPlaceholderText("Optional reminder message...")
        self.task_combo = QComboBox(form)
        self.task_combo.addItem("No linked task", None)
        row2.addWidget(self.message_input, stretch=2)
        row2.addWidget(self.task_combo, stretch=1)
        form_layout.addLayout(row2)

        action_row = QHBoxLayout()
        self.create_button = QPushButton("+ Schedule Reminder", form)
        self.create_button.setObjectName("PrimaryButton")
        self.create_button.clicked.connect(self.on_create_clicked)

        self.snooze_combo = QComboBox(form)
        for mins in (5, 10, 15, 30, 60):
            self.snooze_combo.addItem(f"{mins} min", mins)
        self.snooze_combo.setCurrentIndex(1)  # 10 min

        self.snooze_button = QPushButton("Snooze", form)
        self.snooze_button.clicked.connect(self.on_snooze_clicked)

        self.complete_button = QPushButton("Complete", form)
        self.complete_button.clicked.connect(self.on_complete_clicked)

        self.dismiss_button = QPushButton("Cancel / Dismiss", form)
        self.dismiss_button.setObjectName("DangerButton")
        self.dismiss_button.clicked.connect(self.on_dismiss_clicked)

        self.delete_button = QPushButton("Delete", form)
        self.delete_button.setObjectName("DangerButton")
        self.delete_button.clicked.connect(self.on_delete_clicked)

        action_row.addWidget(self.create_button)
        action_row.addWidget(self.snooze_combo)
        action_row.addWidget(self.snooze_button)
        action_row.addWidget(self.complete_button)
        action_row.addWidget(self.dismiss_button)
        action_row.addWidget(self.delete_button)
        action_row.addStretch(1)
        form_layout.addLayout(action_row)
        layout.addWidget(form)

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
        self._page_offset = max(0, self._page_offset - self._page_size)
        self.refresh()

    @Slot()
    def _on_next_page(self) -> None:
        self._page_offset += self._page_size
        self.refresh()

    @Slot()
    def refresh(self) -> None:
        """Reload reminders and linked task options from SQLite."""
        mode = str(self.filter_combo.currentData() or "all")
        try:
            self._reload_task_choices()
            if mode == "upcoming":
                scheduled = self._service.list_reminders(status="scheduled", limit=self._page_size)
                snoozed = self._service.list_reminders(status="snoozed", limit=self._page_size)
                records = sorted([*scheduled, *snoozed], key=lambda r: (r.remind_at, r.id))[
                    : self._page_size
                ]
            elif mode == "all":
                records = self._service.list_reminders(
                    limit=self._page_size, offset=self._page_offset
                )
            else:
                records = self._service.list_reminders(
                    status=mode, limit=self._page_size, offset=self._page_offset
                )
        except NexaError as exc:
            self.status_label.setText(f"Error loading reminders: {exc}")
            return

        self.reminder_list.clear()
        self._reminders_by_id.clear()
        for rem in records:
            self._reminders_by_id[rem.id] = rem
            when_str = _fmt_local_timestamp(rem.remind_at)
            task_note = f" | task #{rem.task_id}" if rem.task_id is not None else ""
            snooze_note = f" | snoozed x{rem.snooze_count}" if rem.snooze_count else ""
            text = f"#{rem.id} {rem.title} ({rem.status} | {when_str}{snooze_note}{task_note})"
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, rem.id)
            self.reminder_list.addItem(item)

        page_num = (self._page_offset // self._page_size) + 1
        if not records:
            self.list_info_label.setText("No reminders match the current filter.")
        elif mode == "upcoming":
            self.list_info_label.setText(
                f"Showing {len(records)} upcoming reminders (max {self._page_size})."
            )
        else:
            self.list_info_label.setText(
                f"Showing {len(records)} reminders (page {page_num}, max {self._page_size}/page)."
            )
        self.prev_page_button.setEnabled(mode != "upcoming" and self._page_offset > 0)
        self.next_page_button.setEnabled(mode != "upcoming" and len(records) >= self._page_size)

    def _reload_task_choices(self) -> None:
        selected = self.task_combo.currentData()
        self.task_combo.blockSignals(True)
        self.task_combo.clear()
        self.task_combo.addItem("No linked task", None)
        if self._task_service is not None:
            for status in ("pending", "in_progress"):
                for t in self._task_service.list_tasks(status=status, limit=50):
                    self.task_combo.addItem(f"#{t.id}: {t.title}", t.id)
        if selected is not None:
            idx = self.task_combo.findData(selected)
            if idx >= 0:
                self.task_combo.setCurrentIndex(idx)
        self.task_combo.blockSignals(False)

    @Slot()
    def on_create_clicked(self) -> None:
        """Schedule a new local reminder."""
        task_id = self.task_combo.currentData()
        try:
            outcome = self._service.create_reminder(
                self.title_input.text(),
                self.remind_at_input.text(),
                message=self.message_input.text(),
                task_id=task_id,
            )
            self.status_label.setText(outcome.message)
            if outcome.status == "created":
                self.title_input.clear()
                self.remind_at_input.clear()
                self.message_input.clear()
            self.refresh()
            self.reminders_changed.emit()
        except NexaError as exc:
            self.status_label.setText(f"Validation error: {exc}")

    @Slot()
    def on_snooze_clicked(self) -> None:
        """Snooze the selected reminder by the chosen minute interval."""
        current = self.reminder_list.currentItem()
        if current is None:
            self.status_label.setText("Select a reminder first to snooze.")
            return
        rem_id = int(current.data(Qt.ItemDataRole.UserRole))
        mins = int(self.snooze_combo.currentData() or 10)
        try:
            outcome = self._service.snooze_reminder(rem_id, snooze_minutes=mins)
            self.status_label.setText(outcome.message)
            self.refresh()
            self.reminders_changed.emit()
        except NexaError as exc:
            self.status_label.setText(f"Cannot snooze: {exc}")

    @Slot()
    def on_complete_clicked(self) -> None:
        """Mark the selected reminder completed."""
        current = self.reminder_list.currentItem()
        if current is None:
            self.status_label.setText("Select a reminder first to complete.")
            return
        rem_id = int(current.data(Qt.ItemDataRole.UserRole))
        try:
            outcome = self._service.complete_reminder(rem_id)
            self.status_label.setText(outcome.message)
            self.refresh()
            self.reminders_changed.emit()
        except NexaError as exc:
            self.status_label.setText(f"Cannot complete: {exc}")

    @Slot()
    def on_dismiss_clicked(self) -> None:
        """Dismiss/cancel the selected reminder after confirmation."""
        current = self.reminder_list.currentItem()
        if current is None:
            self.status_label.setText("Select a reminder first to cancel.")
            return
        rem_id = int(current.data(Qt.ItemDataRole.UserRole))
        rem = self._reminders_by_id.get(rem_id)
        name = rem.title if rem else f"#{rem_id}"
        if not _ask_confirmation(
            self,
            "Confirm Cancel Reminder",
            f"Dismiss/cancel reminder '{name}'?",
            self._confirm_callback,
        ):
            self.status_label.setText("Reminder cancellation aborted.")
            return
        try:
            outcome = self._service.cancel_reminder(rem_id, user_confirmed=True)
            self.status_label.setText(outcome.message)
            self.refresh()
            self.reminders_changed.emit()
        except NexaError as exc:
            self.status_label.setText(f"Error cancelling reminder: {exc}")

    @Slot()
    def on_delete_clicked(self) -> None:
        """Permanently delete the selected reminder after confirmation."""
        current = self.reminder_list.currentItem()
        if current is None:
            self.status_label.setText("Select a reminder first to delete.")
            return
        rem_id = int(current.data(Qt.ItemDataRole.UserRole))
        rem = self._reminders_by_id.get(rem_id)
        name = rem.title if rem else f"#{rem_id}"
        if not _ask_confirmation(
            self,
            "Confirm Delete Reminder",
            f"Permanently delete reminder '{name}'?",
            self._confirm_callback,
        ):
            self.status_label.setText("Reminder deletion cancelled.")
            return
        try:
            outcome = self._service.delete_reminder(rem_id, user_confirmed=True)
            self.status_label.setText(outcome.message)
            self.refresh()
            self.reminders_changed.emit()
        except NexaError as exc:
            self.status_label.setText(f"Error deleting reminder: {exc}")
