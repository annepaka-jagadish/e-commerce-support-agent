from __future__ import annotations

import pytest

from support_agent.agent.contracts.actions import CallToolAction
from support_agent.agent.contracts.halt import HaltReason
from support_agent.agent.contracts.messages import ToolStep
from support_agent.agent.contracts.state import initial_state
from support_agent.agent.guards.limits import TurnLimits
from support_agent.agent.nodes.tool_executor import call_key, make_tool_executor_node
from support_agent.agent.tools.schemas import ToolCallAction

LIMITS = TurnLimits(
    max_steps=6,
    max_tool_calls=5,
    max_repeated_calls=3,
    max_tool_failures=2,
    max_invalid_actions=2,
    token_budget=20_000,
    turn_timeout_seconds=45.0,
)


def pending(name="get_order_status", arguments=None, call_id="call_1"):
    return CallToolAction(
        call_id=call_id, call=ToolCallAction(name=name, arguments=arguments or {})
    )


def state_with(call, **overrides):
    return {**initial_state(), "pending_call": call, **overrides}


async def test_the_call_is_executed_with_the_turn_context_and_recorded(fx):
    executor = fx.executor(
        responses={"get_order_status": {"status": "ok", "data": {"status": "shipped"}}}
    )
    env = fx.env()
    call = pending(arguments={"order_id": "ORD-1"})
    update = await make_tool_executor_node(executor=executor, limits=LIMITS)(state_with(call), env)

    assert executor.calls == [(call.call, env.tool_ctx)]
    (step,) = update["items"]
    assert step == ToolStep(
        call_id="call_1",
        tool="get_order_status",
        arguments={"order_id": "ORD-1"},
        observation={"status": "ok", "data": {"status": "shipped"}},
    )
    assert update["pending_call"] is None
    assert update["tool_calls"] == 1
    assert update["tool_failures"] == 0


async def test_only_error_observations_count_as_tool_failures(fx):
    responses = {
        "get_order_status": {"status": "error", "code": "TOOL_TIMEOUT"},
        "list_orders": {"status": "denied", "code": "ORDER_NOT_FOUND"},
    }
    node = make_tool_executor_node(executor=fx.executor(responses=responses), limits=LIMITS)

    errored = await node(state_with(pending("get_order_status")), fx.env())
    denied = await node(state_with(pending("list_orders")), fx.env())

    assert errored["tool_failures"] == 1
    assert denied["tool_failures"] == 0


async def test_failures_accumulate_across_calls(fx):
    executor = fx.executor(responses={"get_order_status": {"status": "error"}})
    node = make_tool_executor_node(executor=executor, limits=LIMITS)
    update = await node(state_with(pending(), tool_failures=1, tool_calls=1), fx.env())
    assert (update["tool_failures"], update["tool_calls"]) == (2, 2)


async def test_identical_calls_are_counted_and_different_ones_are_not(fx):
    node = make_tool_executor_node(executor=fx.executor(), limits=LIMITS)
    same = pending(arguments={"order_id": "ORD-1"})

    first = await node(state_with(same), fx.env())
    second = await node(state_with(same, call_counts=first["call_counts"]), fx.env())
    other = await node(
        state_with(pending(arguments={"order_id": "ORD-2"}), call_counts=second["call_counts"]),
        fx.env(),
    )

    assert second["call_counts"][call_key(same)] == 2
    assert other["call_counts"][call_key(same)] == 2
    assert len(other["call_counts"]) == 2


def test_the_call_key_ignores_argument_order():
    a = pending(arguments={"x": 1, "y": 2})
    b = pending(arguments={"y": 2, "x": 1})
    assert call_key(a) == call_key(b)
    assert call_key(pending(arguments={"x": 1})) != call_key(pending(arguments={"x": 2}))


async def test_the_sixth_call_is_refused_before_it_reaches_the_tools(fx):
    executor = fx.executor()
    node = make_tool_executor_node(executor=executor, limits=LIMITS)

    update = await node(state_with(pending(), tool_calls=5), fx.env())

    assert update == {"halt_reason": HaltReason.MAX_TOOL_CALLS, "pending_call": None}
    assert executor.calls == []


async def test_the_fifth_call_is_still_allowed(fx):
    executor = fx.executor()
    node = make_tool_executor_node(executor=executor, limits=LIMITS)
    update = await node(state_with(pending(), tool_calls=4), fx.env())
    assert update["tool_calls"] == 5
    assert len(executor.calls) == 1


async def test_running_without_a_pending_call_is_a_programming_error(fx):
    node = make_tool_executor_node(executor=fx.executor(), limits=LIMITS)
    with pytest.raises(RuntimeError):
        await node(initial_state(), fx.env())


async def test_the_input_state_is_not_mutated(fx):
    node = make_tool_executor_node(executor=fx.executor(), limits=LIMITS)
    state = state_with(pending())
    await node(state, fx.env())
    assert state["items"] == []
    assert state["call_counts"] == {}
