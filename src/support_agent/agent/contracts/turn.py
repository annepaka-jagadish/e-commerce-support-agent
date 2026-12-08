"""Lifecycle status of one turn (one /chat call). Stored as `agent_turns.status`."""

from __future__ import annotations

from enum import StrEnum


class TurnStatus(StrEnum):
    RUNNING = "running"
    COMPLETED = "completed"
    HALTED = "halted"  # stopped by the loop guard; a fixed fallback reply was given
    FAILED = "failed"  # infrastructure failure or a stale/crashed turn; no reply was given
    AWAITING_APPROVAL = "awaiting_approval"  # reserved for the approval slice
