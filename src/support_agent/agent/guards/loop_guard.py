"""The loop guard's decisions. Pure functions over a progress snapshot.

`check_limits` runs before every model call and returns the first tripped check, in a fixed
order, or None. A limit is "at most N": the model may use all N, and the check trips beyond it,
except where noted.
"""

from __future__ import annotations

from support_agent.agent.contracts.halt import HaltReason
from support_agent.agent.guards.limits import TurnLimits, TurnProgress


def check_limits(progress: TurnProgress, limits: TurnLimits) -> HaltReason | None:
    # Cannot make another model call.
    if progress.llm_calls >= limits.max_steps:
        return HaltReason.MAX_STEPS
    # Defensive: the executor node should already refuse (see can_run_tool).
    if progress.tool_calls > limits.max_tool_calls:
        return HaltReason.MAX_TOOL_CALLS
    if progress.max_repeats >= limits.max_repeated_calls:
        return HaltReason.REPEATED_CALLS
    if progress.tool_failures >= limits.max_tool_failures:
        return HaltReason.TOOL_FAILURES
    if progress.consecutive_invalid >= limits.max_invalid_actions:
        return HaltReason.TOO_MANY_INVALID
    if progress.tokens >= limits.token_budget:
        return HaltReason.TOKEN_BUDGET
    if progress.elapsed_seconds >= limits.turn_timeout_seconds:
        return HaltReason.TIMEOUT
    return None


def can_run_tool(progress: TurnProgress, limits: TurnLimits) -> bool:
    """Used by the tool-executor node before running a call, so the limit is never exceeded."""
    return progress.tool_calls < limits.max_tool_calls
