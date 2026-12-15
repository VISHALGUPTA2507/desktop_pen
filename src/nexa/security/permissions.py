"""Centralized capability tiers and 3-level automation permission gate."""

from __future__ import annotations

from enum import StrEnum

from nexa.automation.models import ActionTier, ApprovalStatus
from nexa.automation.policy import ACTION_TIERS, ALWAYS_BLOCKED_ACTIONS
from nexa.core.exceptions import PermissionDeniedError


class CapabilityTier(StrEnum):
    """Security classification for NEXA subsystem actions."""

    READ_ONLY = "read_only"
    LOCAL_STATE = "local_state"
    VOICE_INPUT = "voice_input"
    SYSTEM_ACTION = "system_action"


class PermissionGate:
    """Enforces least-privilege access across voice and 3-level automation."""

    def __init__(self, allow_system_actions: bool = False) -> None:
        self._allow_system_actions = allow_system_actions

    def check(
        self,
        action_name: str,
        tier: CapabilityTier,
        *,
        explicit_user_action: bool = False,
    ) -> None:
        """Verify whether a subsystem capability is permitted under active policy."""
        if tier in {CapabilityTier.READ_ONLY, CapabilityTier.LOCAL_STATE}:
            return
        if tier == CapabilityTier.VOICE_INPUT:
            if not explicit_user_action:
                raise PermissionDeniedError(
                    f"Microphone action '{action_name}' requires explicit user activation; "
                    "background listening is disabled."
                )
            return
        if not self._allow_system_actions:
            raise PermissionDeniedError(
                f"System action '{action_name}' requires explicit user approval and is disabled."
            )

    def evaluate_automation_action(
        self,
        action_name: str,
        *,
        user_confirmed: bool = False,
        allow_restricted_delete: bool = False,
    ) -> tuple[ActionTier, ApprovalStatus]:
        """Authorize a Phase 4 automation action against the immutable 3-level policy.

        AI model output cannot override action tiers or bypass explicit confirmation.
        """
        tier = ACTION_TIERS.get(action_name)
        if tier is None:
            raise PermissionDeniedError(
                f"Unknown or unapproved automation action '{action_name}' is blocked."
            )

        if tier == ActionTier.SAFE:
            return ActionTier.SAFE, ApprovalStatus.AUTO_ALLOWED

        if tier == ActionTier.CONFIRM:
            if not user_confirmed:
                raise PermissionDeniedError(
                    f"Action '{action_name}' requires explicit user confirmation (Level 2)."
                )
            return ActionTier.CONFIRM, ApprovalStatus.CONFIRMED

        # Level 3: Restricted actions
        if action_name in ALWAYS_BLOCKED_ACTIONS:
            raise PermissionDeniedError(
                f"Restricted action '{action_name}' (Level 3) is permanently blocked."
            )

        if action_name == "delete_file":
            if not allow_restricted_delete:
                raise PermissionDeniedError(
                    "File deletion (Level 3) is disabled in security settings."
                )
            if not user_confirmed:
                raise PermissionDeniedError(
                    "File deletion (Level 3) requires explicit user confirmation."
                )
            return ActionTier.RESTRICTED, ApprovalStatus.CONFIRMED

        raise PermissionDeniedError(
            f"Restricted action '{action_name}' (Level 3) is blocked by default."
        )
