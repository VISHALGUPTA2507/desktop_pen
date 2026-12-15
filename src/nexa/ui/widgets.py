"""Lightweight PySide6 chat widgets optimized for low memory usage."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


class ChatInputEdit(QPlainTextEdit):
    """Multi-line prompt editor where Enter or Ctrl+Enter sends and Shift+Enter inserts newline."""

    send_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ChatInput")
        self.setPlaceholderText(
            "Ask NEXA anything... (Enter / Ctrl+Enter to send, Shift+Enter for new line)"
        )
        self.setFixedHeight(76)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        """Send message on Enter or Ctrl+Enter unless Shift is held without Ctrl."""
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            modifiers = event.modifiers()
            if (modifiers & Qt.KeyboardModifier.ControlModifier) or not (
                modifiers & Qt.KeyboardModifier.ShiftModifier
            ):
                event.accept()
                self.send_requested.emit()
                return
        super().keyPressEvent(event)


class MessageBubble(QFrame):
    """Styled single chat message bubble with selectable text."""

    def __init__(
        self,
        role: str,
        content: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._role = role
        is_user = role == "user"
        self.setObjectName("UserBubble" if is_user else "AssistantBubble")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(4)

        role_label = QLabel("You" if is_user else "NEXA", self)
        role_label.setObjectName("BubbleRoleLabel")

        self._body_label = QLabel(content, self)
        self._body_label.setObjectName("BubbleBodyLabel")
        self._body_label.setWordWrap(True)
        self._body_label.setTextFormat(Qt.TextFormat.PlainText)
        self._body_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        layout.addWidget(role_label)
        layout.addWidget(self._body_label)

    @property
    def text(self) -> str:
        """Return current rendered message text."""
        return self._body_label.text()

    def set_text(self, content: str) -> None:
        """Update displayed bubble text during token streaming."""
        self._body_label.setText(content)


class ChatTranscriptWidget(QScrollArea):
    """Bounded scrollable chat transcript supporting smooth token streaming."""

    def __init__(
        self,
        max_visible_bubbles: int = 100,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("ChatScrollArea")
        self.setWidgetResizable(True)
        self._max_visible_bubbles = max(10, max_visible_bubbles)
        self._bubbles: list[MessageBubble] = []
        self._streaming_bubble: MessageBubble | None = None
        self._stream_buffer: list[str] = []
        self._scroll_timer = QTimer(self)
        self._scroll_timer.setSingleShot(True)
        self._scroll_timer.setInterval(0)
        self._scroll_timer.timeout.connect(self._scroll_bar_to_max)

        self._container = QWidget(self)
        self._container.setObjectName("ChatTranscriptContainer")
        self._layout = QVBoxLayout(self._container)
        self._layout.setContentsMargins(18, 16, 18, 16)
        self._layout.setSpacing(10)
        self._layout.addStretch(1)

        self._empty_label = QLabel(
            "Start a local conversation with NEXA (powered by Ollama + Qwen2.5 1.5B).",
            self._container,
        )
        self._empty_label.setObjectName("EmptyStateLabel")
        self._empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_label.setWordWrap(True)
        self._layout.insertWidget(0, self._empty_label)

        self.setWidget(self._container)

    @property
    def bubble_count(self) -> int:
        """Return the number of rendered message bubbles."""
        return len(self._bubbles)

    def clear_messages(self) -> None:
        """Remove all rendered message bubbles and reset streaming state."""
        self._streaming_bubble = None
        self._stream_buffer.clear()
        for bubble in self._bubbles:
            row_widget = bubble.parentWidget()
            bubble.deleteLater()
            if row_widget is not None and row_widget is not self._container:
                self._layout.removeWidget(row_widget)
                row_widget.deleteLater()
        self._bubbles.clear()
        self._empty_label.show()

    def append_message(self, role: str, content: str) -> MessageBubble:
        """Append a styled message bubble while enforcing max visible widget cap."""
        self._empty_label.hide()

        while len(self._bubbles) >= self._max_visible_bubbles:
            oldest = self._bubbles.pop(0)
            row_widget = oldest.parentWidget()
            oldest.deleteLater()
            if row_widget is not None and row_widget is not self._container:
                self._layout.removeWidget(row_widget)
                row_widget.deleteLater()

        row = QWidget(self._container)
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        bubble = MessageBubble(role=role, content=content, parent=row)
        bubble.setMaximumWidth(680)

        if role == "user":
            row_layout.addStretch(1)
            row_layout.addWidget(bubble, stretch=3)
        else:
            row_layout.addWidget(bubble, stretch=3)
            row_layout.addStretch(1)

        insert_index = max(0, self._layout.count() - 1)
        self._layout.insertWidget(insert_index, row)
        self._bubbles.append(bubble)
        self._scroll_to_bottom()
        return bubble

    def begin_assistant_stream(self) -> None:
        """Create a placeholder assistant bubble for live token streaming."""
        self._stream_buffer.clear()
        self._streaming_bubble = self.append_message("assistant", "Thinking...")

    def append_stream_token(self, token: str) -> None:
        """Append a streamed token to the active assistant bubble."""
        if self._streaming_bubble is None:
            self.begin_assistant_stream()
        assert self._streaming_bubble is not None
        self._stream_buffer.append(token)
        self._streaming_bubble.set_text("".join(self._stream_buffer))
        self._scroll_to_bottom()

    def finalize_stream(self) -> None:
        """Finalize the active streaming bubble."""
        if self._streaming_bubble is not None and not self._stream_buffer:
            self.discard_empty_stream()
            return
        self._streaming_bubble = None
        self._stream_buffer.clear()

    def discard_empty_stream(self) -> None:
        """Remove an unused streaming placeholder bubble after an error or early cancel."""
        if self._streaming_bubble is None:
            return
        bubble = self._streaming_bubble
        self._streaming_bubble = None
        self._stream_buffer.clear()
        if bubble in self._bubbles:
            self._bubbles.remove(bubble)
        row_widget = bubble.parentWidget()
        bubble.deleteLater()
        if row_widget is not None and row_widget is not self._container:
            self._layout.removeWidget(row_widget)
            row_widget.deleteLater()
        if not self._bubbles:
            self._empty_label.show()

    def _scroll_to_bottom(self) -> None:
        self._scroll_timer.start()

    def _scroll_bar_to_max(self) -> None:
        scrollbar = self.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())
