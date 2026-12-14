"""Where the turn goes next. Pure functions over state, no framework imports."""

from __future__ import annotations

from support_agent.agent.contracts.state import TurnState

LOOP_GUARD = "loop_guard"
AGENT = "agent"
TOOL_EXECUTOR = "tool_executor"
RETRIEVE = "retrieve"
FALLBACK = "fallback"
DONE = "done"  # the builder maps this to the graph's end


def after_guard(state: TurnState) -> str:
    return FALLBACK if state["halt_reason"] is not None else AGENT


def after_agent(state: TurnState) -> str:
    if state["final_reply"] is not None:
        return DONE
    if state["pending_call"] is not None:
        return TOOL_EXECUTOR
    if state["pending_retrieve"] is not None:
        return RETRIEVE
    return LOOP_GUARD  # invalid action: the guard decides whether to try again


def after_tool(state: TurnState) -> str:
    return FALLBACK if state["halt_reason"] is not None else LOOP_GUARD


def after_retrieve(state: TurnState) -> str:
    return FALLBACK if state["halt_reason"] is not None else LOOP_GUARD
