from __future__ import annotations

from support_agent.agent.contracts.halt import HaltReason
from support_agent.agent.contracts.state import initial_state
from support_agent.agent.guards.limits import TurnLimits
from support_agent.agent.nodes.loop_guard import make_loop_guard_node

LIMITS = TurnLimits(
    max_steps=6,
    max_tool_calls=5,
    max_repeated_calls=3,
    max_tool_failures=2,
    max_invalid_actions=2,
    token_budget=20_000,
    turn_timeout_seconds=45.0,
)


async def test_a_fresh_turn_passes(fx):
    node = make_loop_guard_node(limits=LIMITS, clock=lambda: 1.0)
    assert await node(initial_state(), fx.env(started_at=0.0)) == {"halt_reason": None}


async def test_the_step_limit_stops_the_turn(fx):
    state = {**initial_state(), "llm_calls": 6}
    update = await make_loop_guard_node(limits=LIMITS)(state, fx.env())
    assert update == {"halt_reason": HaltReason.MAX_STEPS}


async def test_repeated_identical_calls_stop_the_turn(fx):
    state = {**initial_state(), "call_counts": {"a": 1, "b": 3}}
    update = await make_loop_guard_node(limits=LIMITS)(state, fx.env())
    assert update == {"halt_reason": HaltReason.REPEATED_CALLS}


async def test_tokens_are_prompt_plus_completion(fx):
    state = {**initial_state(), "prompt_tokens": 19_000, "completion_tokens": 1_000}
    update = await make_loop_guard_node(limits=LIMITS)(state, fx.env())
    assert update == {"halt_reason": HaltReason.TOKEN_BUDGET}


async def test_elapsed_time_is_measured_from_the_turn_start(fx):
    node = make_loop_guard_node(limits=LIMITS, clock=lambda: 150.0)
    assert await node(initial_state(), fx.env(started_at=110.0)) == {"halt_reason": None}  # 40 s
    assert await node(initial_state(), fx.env(started_at=104.0)) == {
        "halt_reason": HaltReason.TIMEOUT  # 46 s
    }


async def test_failures_and_invalid_actions_stop_the_turn(fx):
    node = make_loop_guard_node(limits=LIMITS)
    failing = {**initial_state(), "tool_failures": 2}
    confused = {**initial_state(), "consecutive_invalid": 2}
    assert (await node(failing, fx.env()))["halt_reason"] is HaltReason.TOOL_FAILURES
    assert (await node(confused, fx.env()))["halt_reason"] is HaltReason.TOO_MANY_INVALID
