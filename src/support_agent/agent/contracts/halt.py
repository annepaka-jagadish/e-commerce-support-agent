"""Why a turn was stopped by the loop guard. Stored as `agent_turns.halt_reason`."""

from __future__ import annotations

from enum import StrEnum


class HaltReason(StrEnum):
    MAX_STEPS = "max_steps"
    MAX_TOOL_CALLS = "max_tool_calls"
    REPEATED_CALLS = "repeated_calls"
    TOOL_FAILURES = "tool_failures"
    TOO_MANY_INVALID = "too_many_invalid"
    TOKEN_BUDGET = "token_budget"
    TIMEOUT = "timeout"
