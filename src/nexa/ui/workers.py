"""Background QObject workers executed inside QThread for responsive UI."""

from __future__ import annotations

import logging
import threading

from PySide6.QtCore import QObject, Signal, Slot

from nexa.automation.models import ActionRequest
from nexa.core.chat_controller import ChatController
from nexa.core.exceptions import NexaError
from nexa.voice.base import RecordedAudio
from nexa.voice.manager import VoiceManager

logger = logging.getLogger(__name__)


class HealthCheckWorker(QObject):
    """Runs local AI health checks off the GUI thread."""

    completed = Signal(object)
    failed = Signal(str)
    finished = Signal()

    def __init__(self, controller: ChatController) -> None:
        super().__init__()
        self._controller = controller

    @Slot()
    def run(self) -> None:
        """Execute provider health check and emit result."""
        try:
            status = self._controller.check_health()
            self.completed.emit(status)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Unexpected error during Ollama health check")
            self.failed.emit(f"Health check failed: {exc}")
        finally:
            self.finished.emit()


class ChatStreamWorker(QObject):
    """Streams an AI response in a QThread without blocking the GUI event loop."""

    chunk_received = Signal(str)
    completed = Signal(int, object)
    cancelled = Signal(int, object)
    failed = Signal(int, str)
    finished = Signal()

    def __init__(
        self,
        controller: ChatController,
        conversation_id: int,
        cancel_event: threading.Event,
    ) -> None:
        super().__init__()
        self._controller = controller
        self._conversation_id = conversation_id
        self._cancel_event = cancel_event

    @Slot()
    def run(self) -> None:
        """Stream response chunks and emit completion, cancellation, or error."""
        try:
            saved_message = self._controller.generate_assistant_reply(
                conversation_id=self._conversation_id,
                on_chunk=self.chunk_received.emit,
                cancel_event=self._cancel_event,
            )
            if self._cancel_event.is_set():
                self.cancelled.emit(self._conversation_id, saved_message)
            else:
                self.completed.emit(self._conversation_id, saved_message)
        except NexaError as exc:
            logger.warning("Chat request failed: %s", exc)
            self.failed.emit(self._conversation_id, str(exc))
        except Exception as exc:  # noqa: BLE001
            logger.exception("Unexpected error during chat streaming")
            self.failed.emit(self._conversation_id, f"Unexpected error: {exc}")
        finally:
            self.finished.emit()


class VoiceTranscribeWorker(QObject):
    """Transcribes captured in-memory PCM audio in a QThread using local CPU STT."""

    transcribed = Signal(str)
    no_speech = Signal()
    failed = Signal(str)
    finished = Signal()

    def __init__(
        self,
        voice_manager: VoiceManager,
        audio: RecordedAudio,
        cancel_event: threading.Event,
    ) -> None:
        super().__init__()
        self._voice_manager = voice_manager
        self._audio = audio
        self._cancel_event = cancel_event

    @Slot()
    def run(self) -> None:
        """Transcribe recorded audio and emit text, silence notice, or error."""
        try:
            text = self._voice_manager.transcribe_audio(
                self._audio,
                cancel_event=self._cancel_event,
            )
            if self._cancel_event.is_set():
                return
            if not text:
                self.no_speech.emit()
            else:
                self.transcribed.emit(text)
        except NexaError as exc:
            logger.warning("Voice transcription failed: %s", exc)
            self.failed.emit(str(exc))
        except Exception as exc:  # noqa: BLE001
            logger.exception("Unexpected error during voice transcription")
            self.failed.emit(f"Transcription error: {exc}")
        finally:
            self.finished.emit()


class IntentRouteWorker(QObject):
    """Classifies and validates text or voice commands off the GUI thread."""

    routed = Signal(int, object)
    cancelled = Signal(int)
    failed = Signal(int, str)
    finished = Signal()

    def __init__(
        self,
        controller: ChatController,
        conversation_id: int,
        user_text: str,
        source: str,
        cancel_event: threading.Event,
    ) -> None:
        super().__init__()
        self._controller = controller
        self._conversation_id = conversation_id
        self._user_text = user_text
        self._source = source
        self._cancel_event = cancel_event

    @Slot()
    def run(self) -> None:
        """Run hybrid fast-path + local LLM intent classification in a QThread."""
        try:
            result = self._controller.route_user_input(
                self._user_text,
                source=self._source,
                cancel_event=self._cancel_event,
            )
            if self._cancel_event.is_set():
                self.cancelled.emit(self._conversation_id)
            else:
                self.routed.emit(self._conversation_id, result)
        except NexaError as exc:
            if self._cancel_event.is_set():
                self.cancelled.emit(self._conversation_id)
                return
            logger.warning("Intent classification failed: %s", exc)
            self.failed.emit(self._conversation_id, str(exc))
        except Exception as exc:  # noqa: BLE001
            if self._cancel_event.is_set():
                self.cancelled.emit(self._conversation_id)
                return
            logger.exception("Unexpected error during intent classification")
            self.failed.emit(self._conversation_id, f"Command routing error: {exc}")
        finally:
            self.finished.emit()


class AutomationExecuteWorker(QObject):
    """Executes an approved Stage 3 desktop automation action in a QThread."""

    completed = Signal(int, object)
    failed = Signal(int, str)
    finished = Signal()

    def __init__(
        self,
        controller: ChatController,
        conversation_id: int,
        request: ActionRequest,
        user_confirmed: bool,
        cancel_event: threading.Event,
    ) -> None:
        super().__init__()
        self._controller = controller
        self._conversation_id = conversation_id
        self._request = request
        self._user_confirmed = user_confirmed
        self._cancel_event = cancel_event

    @Slot()
    def run(self) -> None:
        """Execute automation request cleanly and emit normalized ActionResult."""
        try:
            result = self._controller.execute_automation_action(
                self._request,
                user_confirmed=self._user_confirmed,
                cancel_event=self._cancel_event,
            )
            self.completed.emit(self._conversation_id, result)
        except NexaError as exc:
            logger.warning("Automation action execution failed: %s", exc)
            self.failed.emit(self._conversation_id, str(exc))
        except Exception as exc:  # noqa: BLE001
            logger.exception("Unexpected error executing automation action")
            self.failed.emit(self._conversation_id, f"Automation error: {exc}")
        finally:
            self.finished.emit()
