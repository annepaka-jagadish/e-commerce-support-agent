from __future__ import annotations

from support_agent.agent.contracts.actions import CallToolAction
from support_agent.agent.contracts.halt import HaltReason
from support_agent.agent.contracts.state import initial_state
from support_agent.agent.graph import routing
from support_agent.agent.tools.schemas import ToolCallAction


def pending() -> CallToolAction:
    return CallToolAction(call_id="c1", call=ToolCallAction(name="list_orders", arguments={}))


def test_the_guard_sends_a_halted_turn_to_the_fallback():
    assert routing.after_guard(initial_state()) == routing.AGENT
    halted = {**initial_state(), "halt_reason": HaltReason.TIMEOUT}
    assert routing.after_guard(halted) == routing.FALLBACK


def test_after_the_agent_a_reply_ends_the_turn():
    state = {**initial_state(), "final_reply": "Hello"}
    assert routing.after_agent(state) == routing.DONE


def test_after_the_agent_a_pending_call_goes_to_the_tools():
    state = {**initial_state(), "pending_call": pending()}
    assert routing.after_agent(state) == routing.TOOL_EXECUTOR


def test_after_the_agent_an_invalid_action_goes_back_to_the_guard():
    assert routing.after_agent(initial_state()) == routing.LOOP_GUARD


def test_a_reply_wins_over_a_pending_call():
    state = {**initial_state(), "final_reply": "Hi", "pending_call": pending()}
    assert routing.after_agent(state) == routing.DONE


def test_after_a_tool_the_turn_loops_back_or_falls_back():
    assert routing.after_tool(initial_state()) == routing.LOOP_GUARD
    halted = {**initial_state(), "halt_reason": HaltReason.MAX_TOOL_CALLS}
    assert routing.after_tool(halted) == routing.FALLBACK
