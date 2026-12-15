"""System tray integration and programmatic icon builder for NEXA."""

from __future__ import annotations

from PySide6.QtCore import QObject, QRectF, Qt, Signal
from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QMenu, QSystemTrayIcon


def create_nexa_tray_icon() -> QIcon:
    """Render a crisp programmatic NEXA icon without external asset dependencies."""
    pixmap = QPixmap(64, 64)
    pixmap.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    painter.setPen(QPen(QColor("#38bdf8"), 3.0))
    painter.setBrush(QColor("#0f172a"))
    painter.drawRoundedRect(QRectF(6.0, 10.0, 52.0, 44.0), 16.0, 16.0)

    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor("#020617"))
    painter.drawRoundedRect(QRectF(14.0, 20.0, 36.0, 22.0), 8.0, 8.0)

    painter.setBrush(QColor("#38bdf8"))
    painter.drawRoundedRect(QRectF(20.0, 26.0, 7.0, 10.0), 3.5, 3.5)
    painter.drawRoundedRect(QRectF(37.0, 26.0, 7.0, 10.0), 3.5, 3.5)
    painter.end()

    return QIcon(pixmap)


class TrayManager(QObject):
    """Manages the Windows system tray icon and quick actions menu."""

    open_quick_chat_requested = Signal()
    open_full_chat_requested = Signal()
    toggle_companion_requested = Signal()
    settings_requested = Signal()
    quit_requested = Signal()

    def __init__(
        self,
        *,
        companion_visible: bool = True,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._tray: QSystemTrayIcon | None = None
        self.menu = QMenu()
        self.action_quick_chat = QAction("Open Quick Chat", self.menu)
        self.action_full_chat = QAction("Open Full Chat", self.menu)
        self.action_toggle_companion = QAction(
            "Hide Companion" if companion_visible else "Show Companion",
            self.menu,
        )
        self.action_settings = QAction("Settings", self.menu)
        self.action_quit = QAction("Quit NEXA", self.menu)

        self.action_quick_chat.triggered.connect(self.open_quick_chat_requested.emit)
        self.action_full_chat.triggered.connect(self.open_full_chat_requested.emit)
        self.action_toggle_companion.triggered.connect(self.toggle_companion_requested.emit)
        self.action_settings.triggered.connect(self.settings_requested.emit)
        self.action_quit.triggered.connect(self.quit_requested.emit)

        self.menu.addAction(self.action_quick_chat)
        self.menu.addAction(self.action_full_chat)
        self.menu.addAction(self.action_toggle_companion)
        self.menu.addSeparator()
        self.menu.addAction(self.action_settings)
        self.menu.addSeparator()
        self.menu.addAction(self.action_quit)

        if QSystemTrayIcon.isSystemTrayAvailable():
            tray = QSystemTrayIcon(create_nexa_tray_icon(), self)
            tray.setToolTip("NEXA — Local AI Desktop Companion")
            tray.setContextMenu(self.menu)
            tray.activated.connect(self._on_activated)
            tray.messageClicked.connect(self.open_full_chat_requested.emit)
            tray.show()
            self._tray = tray

    @property
    def is_available(self) -> bool:
        """Return whether a system tray icon is active."""
        return self._tray is not None

    def show_notification(self, title: str, message: str, *, duration_ms: int = 8000) -> bool:
        """Display a desktop tray notification safely when system tray alerts are supported."""
        if self._tray is None or not QSystemTrayIcon.supportsMessages():
            return False
        self._tray.showMessage(
            title,
            message,
            QSystemTrayIcon.MessageIcon.Information,
            max(1000, int(duration_ms)),
        )
        return True

    def set_companion_visible(self, visible: bool) -> None:
        """Update the Show/Hide Companion menu label."""
        self.action_toggle_companion.setText("Hide Companion" if visible else "Show Companion")

    def _on_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self.open_full_chat_requested.emit()

    def close(self) -> None:
        """Hide and clean up the system tray icon on exit."""
        if self._tray is not None:
            self._tray.hide()
            self._tray.deleteLater()
            self._tray = None
