"""Single-instance guard using Qt local sockets (zero extra dependencies)."""

from __future__ import annotations

import logging

from PySide6.QtCore import QObject, Signal
from PySide6.QtNetwork import QLocalServer, QLocalSocket

logger = logging.getLogger(__name__)

_ACTIVATE_MESSAGE = b"ACTIVATE"


class SingleInstanceGuard(QObject):
    """Prevents duplicate desktop instances and forwards activation requests."""

    activation_requested = Signal()

    def __init__(
        self,
        server_name: str = "nexa-desktop-companion-v1",
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._server_name = server_name
        self._server: QLocalServer | None = None

    def try_acquire(self) -> bool:
        """Attempt to claim primary instance ownership.

        Returns:
            True if this process is the primary instance, False if an existing
            instance is already running (after notifying it to activate).
        """
        probe = QLocalSocket()
        probe.connectToServer(self._server_name)
        if probe.waitForConnected(250):
            probe.write(_ACTIVATE_MESSAGE)
            probe.flush()
            probe.waitForBytesWritten(250)
            probe.disconnectFromServer()
            return False

        # Clean up any stale socket left behind after an unclean crash.
        QLocalServer.removeServer(self._server_name)
        server = QLocalServer(self)
        server.newConnection.connect(self._on_new_connection)
        if not server.listen(self._server_name):
            logger.warning("Could not listen on local instance socket '%s'", self._server_name)
            return True

        self._server = server
        return True

    def _on_new_connection(self) -> None:
        if self._server is None:
            return
        while self._server.hasPendingConnections():
            client = self._server.nextPendingConnection()
            if client is None:
                continue
            client.waitForReadyRead(100)
            payload = bytes(client.readAll())
            client.close()
            client.deleteLater()
            if _ACTIVATE_MESSAGE in payload or not payload:
                self.activation_requested.emit()

    def close(self) -> None:
        """Release the local server cleanly on application exit."""
        if self._server is not None:
            self._server.close()
            self._server.deleteLater()
            self._server = None
            QLocalServer.removeServer(self._server_name)
