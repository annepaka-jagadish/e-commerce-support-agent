"""Shared by the nodes: turns state into the snapshot the loop guard judges."""

from __future__ import annotations

from support_agent.agent.contracts.state import TurnState
from support_agent.agent.guards.limits import TurnProgress


def progress_from_state(state: TurnState, *, elapsed_seconds: float) -> TurnProgress:
    return TurnProgress(
        llm_calls=state["llm_calls"],
        tool_calls=state["tool_calls"],
        max_repeats=max(state["call_counts"].values(), default=0),
        tool_failures=state["tool_failures"],
        consecutive_invalid=state["consecutive_invalid"],
        tokens=state["prompt_tokens"] + state["completion_tokens"],
        elapsed_seconds=elapsed_seconds,
    )
