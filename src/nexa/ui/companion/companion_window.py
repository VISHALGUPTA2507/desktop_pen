"""Frameless transparent floating desktop companion window for NEXA."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QPoint, Qt, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QContextMenuEvent,
    QEnterEvent,
    QGuiApplication,
    QHideEvent,
    QMouseEvent,
    QShowEvent,
)
from PySide6.QtWidgets import QApplication, QMenu, QVBoxLayout, QWidget

from nexa.ui.companion.mascot_widget import MascotWidget
from nexa.ui.companion.settings import (
    CompanionSettings,
    clamp_position_to_screens,
)
from nexa.ui.companion.state_machine import MascotStateMachine

_DRAG_THRESHOLD_PX = 5


class CompanionWindow(QWidget):
    """Floating desktop mascot window supporting drag, click, double-click, and menu."""

    quick_chat_requested = Signal()
    full_chat_requested = Signal()
    settings_requested = Signal()
    hide_requested = Signal()
    exit_requested = Signal()
    position_committed = Signal(int, int)

    def __init__(
        self,
        state_machine: MascotStateMachine,
        settings: CompanionSettings,
        *,
        single_click_delay_ms: int | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._machine = state_machine
        self._settings = settings
        self._dragging = False
        self._drag_started = False
        self._press_global_pos = QPoint()
        self._window_press_pos = QPoint()

        delay = (
            single_click_delay_ms
            if single_click_delay_ms is not None
            else min(240, max(120, QApplication.doubleClickInterval() // 2))
        )
        self._single_click_timer = QTimer(self)
        self._single_click_timer.setSingleShot(True)
        self._single_click_timer.setInterval(delay)
        self._single_click_timer.timeout.connect(self.quick_chat_requested.emit)

        self.setObjectName("CompanionWindow")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("NEXA Companion — Click: Quick Chat | Double-click: Full Chat")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.mascot = MascotWidget(state_machine, size=settings.character_size, parent=self)
        layout.addWidget(self.mascot)

        self.context_menu = self._build_context_menu()
        self._apply_window_flags(settings.always_on_top)
        self.apply_settings(settings)
        self._connect_display_signals()

    def _build_context_menu(self) -> QMenu:
        menu = QMenu(self)
        self.action_quick_chat = QAction("Open Quick Chat", menu)
        self.action_full_chat = QAction("Open Full Chat", menu)
        self.action_settings = QAction("Settings", menu)
        self.action_hide = QAction("Hide Companion", menu)
        self.action_exit = QAction("Exit NEXA", menu)

        self.action_quick_chat.triggered.connect(self.quick_chat_requested.emit)
        self.action_full_chat.triggered.connect(self.full_chat_requested.emit)
        self.action_settings.triggered.connect(self.settings_requested.emit)
        self.action_hide.triggered.connect(self.hide_requested.emit)
        self.action_exit.triggered.connect(self.exit_requested.emit)

        menu.addAction(self.action_quick_chat)
        menu.addAction(self.action_full_chat)
        menu.addSeparator()
        menu.addAction(self.action_settings)
        menu.addAction(self.action_hide)
        menu.addSeparator()
        menu.addAction(self.action_exit)
        return menu

    def _apply_window_flags(self, always_on_top: bool) -> None:
        flags = Qt.WindowType.FramelessWindowHint | Qt.WindowType.Tool
        if always_on_top:
            flags |= Qt.WindowType.WindowStaysOnTopHint
        was_visible = self.isVisible()
        self.setWindowFlags(flags)
        if was_visible:
            self.show()

    def _connect_display_signals(self) -> None:
        app = QGuiApplication.instance()
        if isinstance(app, QGuiApplication):
            app.screenAdded.connect(lambda _s: self.ensure_within_screens())
            app.screenRemoved.connect(lambda _s: self.ensure_within_screens())
            app.primaryScreenChanged.connect(lambda _s: self.ensure_within_screens())

    def apply_settings(self, settings: CompanionSettings) -> None:
        """Apply character size, animation mode, topmost flag, and clamped position."""
        topmost_changed = settings.always_on_top != self._settings.always_on_top
        self._settings = settings
        self.mascot.set_character_size(settings.character_size)
        self.setFixedSize(settings.character_size, settings.character_size)
        self._machine.set_animations_enabled(settings.animations_enabled)

        if topmost_changed:
            self._apply_window_flags(settings.always_on_top)

        target_pos = clamp_position_to_screens(
            settings.position_x,
            settings.position_y,
            self.width(),
            self.height(),
        )
        self.move(target_pos)

    def ensure_within_screens(self) -> None:
        """Re-clamp current window position after monitor or resolution changes."""
        clamped = clamp_position_to_screens(
            self.x(),
            self.y(),
            self.width(),
            self.height(),
        )
        if clamped != self.pos():
            self.move(clamped)
            self.position_committed.emit(clamped.x(), clamped.y())

    def enterEvent(self, event: QEnterEvent) -> None:  # noqa: N802
        """Trigger subtle hover reaction."""
        self._machine.set_hovered(True)
        super().enterEvent(event)

    def leaveEvent(self, event: QEvent) -> None:  # noqa: N802
        """Relax hover reaction when pointer leaves."""
        self._machine.set_hovered(False)
        super().leaveEvent(event)

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        """Resume mascot animations when shown and validate screen bounds."""
        self.ensure_within_screens()
        self._machine.set_active(True)
        super().showEvent(event)

    def hideEvent(self, event: QHideEvent) -> None:  # noqa: N802
        """Pause mascot animation timer while hidden to save CPU/GPU."""
        self._machine.set_hovered(False)
        self._machine.set_active(False)
        super().hideEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        """Begin potential drag or click interaction on left button press."""
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._drag_started = False
            self._press_global_pos = event.globalPosition().toPoint()
            self._window_press_pos = self.pos()
            self._machine.record_interaction()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        """Drag companion smoothly once movement exceeds click threshold."""
        if self._dragging and (event.buttons() & Qt.MouseButton.LeftButton):
            delta = event.globalPosition().toPoint() - self._press_global_pos
            if not self._drag_started and delta.manhattanLength() >= _DRAG_THRESHOLD_PX:
                self._drag_started = True
                self._single_click_timer.stop()
            if self._drag_started:
                target = self._window_press_pos + delta
                clamped = clamp_position_to_screens(
                    target.x(),
                    target.y(),
                    self.width(),
                    self.height(),
                )
                self.move(clamped)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        """Commit dragged position or schedule single-click Quick Chat."""
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            was_drag = self._drag_started
            self._dragging = False
            self._drag_started = False
            if was_drag:
                self.position_committed.emit(self.x(), self.y())
            else:
                self._single_click_timer.start()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        """Cancel single-click and open full NEXA application on double-click."""
        if event.button() == Qt.MouseButton.LeftButton:
            self._single_click_timer.stop()
            self._dragging = False
            self._drag_started = False
            self._machine.record_interaction()
            self.full_chat_requested.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def contextMenuEvent(self, event: QContextMenuEvent) -> None:  # noqa: N802
        """Open right-click context menu."""
        self._single_click_timer.stop()
        self._machine.record_interaction()
        self.context_menu.popup(event.globalPos())
        event.accept()
