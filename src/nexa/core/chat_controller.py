"""Application controller coordinating UI requests, AI streaming, and SQLite memory."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable

from nexa.ai.base import AIHealthStatus, AIRequestOptions
from nexa.ai.context_builder import ContextBuilder
from nexa.ai.manager import ProviderManager
from nexa.automation.coordinator import AutomationCoordinator
from nexa.automation.intent_router import IntentKind, IntentRouter, IntentRouteResult
from nexa.automation.models import (
    ActionRequest,
    ActionResult,
    ActionTier,
    ApprovalStatus,
    ExecutionStatus,
)
from nexa.core.config import AIConfig
from nexa.core.exceptions import ValidationError
from nexa.memory.service import DEFAULT_MAX_MEMORY_CONTEXT_CHARS, DEFAULT_TOP_K, MemoryService
from nexa.storage.models import ConversationRecord, MessageRecord
from nexa.storage.repositories import ConversationRepository

logger = logging.getLogger(__name__)


def _derive_title(text: str, max_len: int = 42) -> str:
    single_line = " ".join(text.split())
    if len(single_line) <= max_len:
        return single_line or "New Chat"
    return f"{single_line[: max_len - 3].rstrip()}..."


class ChatController:
    """UI-independent controller orchestrating local chat, context, and persistence."""

    def __init__(
        self,
        provider_manager: ProviderManager,
        repository: ConversationRepository,
        context_builder: ContextBuilder,
        ai_config: AIConfig,
        intent_router: IntentRouter | None = None,
        automation_coordinator: AutomationCoordinator | None = None,
        memory_service: MemoryService | None = None,
    ) -> None:
        self._provider_manager = provider_manager
        self._repository = repository
        self._context_builder = context_builder
        self._ai_config = ai_config
        self._intent_router = intent_router
        self._automation_coordinator = automation_coordinator
        self._memory_service = memory_service

    @property
    def intent_router(self) -> IntentRouter | None:
        """Return the configured Phase 4 intent router, if enabled."""
        return self._intent_router

    @property
    def automation_coordinator(self) -> AutomationCoordinator | None:
        """Return the configured Stage 3 automation coordinator, if enabled."""
        return self._automation_coordinator

    @property
    def memory_service(self) -> MemoryService | None:
        """Return the configured Phase 5 personal memory service, if enabled."""
        return self._memory_service

    def route_user_input(
        self,
        user_text: str,
        *,
        source: str = "text",
        user_confirmed: bool = False,
        use_llm: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> IntentRouteResult:
        """Classify and validate a text or voice command without executing it.

        Both desktop chat inputs and transcribed voice utterances share this
        single intent pipeline while preserving normal conversation fallback.
        """
        if self._intent_router is None:
            return IntentRouteResult(
                kind=IntentKind.CHAT,
                source_path="no_router",
                confidence=1.0,
                message="Intent router unavailable; falling back to normal chat.",
            )
        return self._intent_router.route(
            user_text,
            source=source,
            user_confirmed=user_confirmed,
            use_llm=use_llm,
            cancel_event=cancel_event,
        )

    @property
    def active_model(self) -> str:
        """Return the configured local model identifier."""
        return self._ai_config.model

    def check_health(self) -> AIHealthStatus:
        """Check local AI provider readiness."""
        return self._provider_manager.health_check(self._ai_config.model)

    def list_conversations(self, limit: int = 50) -> list[ConversationRecord]:
        """List recent conversations ordered by most recently updated."""
        return self._repository.list_conversations(limit=limit)

    def create_conversation(self, title: str = "New Chat") -> ConversationRecord:
        """Create a new persisted conversation."""
        return self._repository.create_conversation(title=title, model_name=self._ai_config.model)

    def get_messages(self, conversation_id: int, limit: int = 100) -> list[MessageRecord]:
        """Fetch bounded message history for a conversation."""
        return self._repository.list_messages(conversation_id=conversation_id, limit=limit)

    def delete_conversation(self, conversation_id: int) -> None:
        """Delete a conversation and its stored messages."""
        self._repository.delete_conversation(conversation_id)

    def save_user_message(
        self,
        conversation_id: int,
        user_text: str,
    ) -> tuple[ConversationRecord, MessageRecord]:
        """Validate and persist a user message, auto-titling new conversations."""
        clean_text = user_text.strip()
        if not clean_text:
            raise ValidationError("Please enter a message before sending.")

        conversation = self._repository.get_conversation(conversation_id)
        if conversation is None:
            conversation = self.create_conversation(title=_derive_title(clean_text))
        elif conversation.title == "New Chat":
            existing = self._repository.list_messages(conversation.id, limit=1)
            if not existing:
                new_title = _derive_title(clean_text)
                self._repository.rename_conversation(conversation.id, new_title)
                conversation = self._repository.get_conversation(conversation.id) or conversation

        saved = self._repository.add_message(conversation.id, "user", clean_text)
        return conversation, saved

    def generate_assistant_reply(
        self,
        conversation_id: int,
        on_chunk: Callable[[str], None],
        cancel_event: threading.Event | None = None,
    ) -> MessageRecord | None:
        """Stream an assistant reply for the latest conversation state and persist it."""
        recent = self._repository.get_recent_messages(
            conversation_id,
            limit=self._ai_config.max_history_messages,
        )
        memories = ()
        if self._memory_service is not None:
            latest_user_text = next(
                (msg.content for msg in reversed(recent) if msg.role == "user"),
                "",
            )
            if latest_user_text:
                memories = tuple(
                    self._memory_service.retrieve_relevant_memories(
                        latest_user_text,
                        limit=DEFAULT_TOP_K,
                        max_chars=DEFAULT_MAX_MEMORY_CONTEXT_CHARS,
                    )
                )
        prompt_messages = self._context_builder.build(
            [(msg.role, msg.content) for msg in recent],
            memories=memories,
        )
        options = AIRequestOptions(
            model=self._ai_config.model,
            num_ctx=self._ai_config.num_ctx,
            temperature=self._ai_config.temperature,
        )

        collected: list[str] = []
        for chunk in self._provider_manager.chat_stream(
            prompt_messages,
            options=options,
            cancel_event=cancel_event,
        ):
            if cancel_event is not None and cancel_event.is_set():
                break
            if chunk.content:
                collected.append(chunk.content)
                on_chunk(chunk.content)

        full_text = "".join(collected).strip()
        if not full_text:
            return None

        return self._repository.add_message(conversation_id, "assistant", full_text)

    def save_assistant_message(self, conversation_id: int, content: str) -> MessageRecord:
        """Persist a completed assistant response (e.g., automation result or clarification)."""
        clean = content.strip() or "Done."
        return self._repository.add_message(conversation_id, "assistant", clean)

    def execute_automation_action(
        self,
        request: ActionRequest,
        *,
        user_confirmed: bool = False,
        cancel_event: threading.Event | None = None,
    ) -> ActionResult:
        """Execute a validated automation action via AutomationCoordinator."""
        if self._automation_coordinator is None:
            return ActionResult(
                action_id=request.action_id,
                action_name=request.action_name,
                tier=ActionTier.RESTRICTED,
                approval_status=ApprovalStatus.BLOCKED,
                execution_status=ExecutionStatus.REJECTED,
                message="Automation execution is not configured.",
                error="Automation coordinator unavailable.",
            )
        return self._automation_coordinator.execute_request(
            request,
            user_confirmed=user_confirmed,
            cancel_event=cancel_event,
        )

    def record_denied_action(self, request: ActionRequest) -> ActionResult:
        """Audit-log a Level 2 action declined by the user in the confirmation UI."""
        if self._automation_coordinator is None:
            return ActionResult(
                action_id=request.action_id,
                action_name=request.action_name,
                tier=ActionTier.CONFIRM,
                approval_status=ApprovalStatus.DENIED,
                execution_status=ExecutionStatus.REJECTED,
                message=f"Cancelled '{request.action_name}'.",
                error="Confirmation declined.",
            )
        return self._automation_coordinator.record_user_denied(request)
