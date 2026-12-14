"""Unit tests for pure routing functions. No graph, no nodes."""

from __future__ import annotations

from support_agent.agent.contracts.actions import CallToolAction, RetrieveAction
from support_agent.agent.contracts.state import TurnState, initial_state
from support_agent.agent.graph import routing
from support_agent.agent.tools.schemas import ToolCallAction


def _state(**overrides) -> TurnState:
    s = initial_state()
    s.update(overrides)
    return s


def _call_tool(call_id: str = "c1", name: str = "list_orders") -> CallToolAction:
    return CallToolAction(call_id=call_id, call=ToolCallAction(name=name, arguments={}))


def _retrieve(call_id: str = "r1", queries: tuple[str, ...] = ("return",)) -> RetrieveAction:
    return RetrieveAction(call_id=call_id, queries=queries)


# --- after_agent ---------------------------------------------------------


def test_after_agent_reply_wins() -> None:
    s = _state(final_reply="hi", pending_call=_call_tool(), pending_retrieve=_retrieve())
    assert routing.after_agent(s) == routing.DONE


def test_after_agent_tool_call() -> None:
    s = _state(pending_call=_call_tool())
    assert routing.after_agent(s) == routing.TOOL_EXECUTOR


def test_after_agent_retrieve() -> None:
    s = _state(pending_retrieve=_retrieve())
    assert routing.after_agent(s) == routing.RETRIEVE


def test_after_agent_invalid_action_goes_to_guard() -> None:
    s = _state()
    assert routing.after_agent(s) == routing.LOOP_GUARD


def test_after_agent_tool_beats_retrieve() -> None:
    # pending_call takes precedence. The action invariant means only one is ever set,
    # but the routing order is explicit so a future bug in the agent node is caught.
    s = _state(pending_call=_call_tool(), pending_retrieve=_retrieve())
    assert routing.after_agent(s) == routing.TOOL_EXECUTOR


# --- after_retrieve ------------------------------------------------------


def test_after_retrieve_goes_to_guard() -> None:
    assert routing.after_retrieve(_state()) == routing.LOOP_GUARD


def test_after_retrieve_halt_goes_to_fallback() -> None:
    from support_agent.agent.contracts.halt import HaltReason

    s = _state(halt_reason=HaltReason.MAX_STEPS)
    assert routing.after_retrieve(s) == routing.FALLBACK


# --- initial_state sanity ------------------------------------------------


def test_initial_state_has_retrieve_fields() -> None:
    s = initial_state()
    assert s["pending_retrieve"] is None
    assert s["retrieve_calls"] == 0
    assert s["tool_calls"] == 0
