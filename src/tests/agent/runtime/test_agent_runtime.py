from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import date

import pytest

from support_agent.agent.contracts.halt import HaltReason
from support_agent.agent.contracts.llm import LLMUnavailable
from support_agent.agent.contracts.turn import TurnStatus
from support_agent.agent.graph.builder import build_graph
from support_agent.agent.guards.fallback_replies import fallback_reply
from support_agent.agent.guards.limits import TurnLimits
from support_agent.agent.nodes.agent import make_agent_node
from support_agent.agent.nodes.fallback import fallback
from support_agent.agent.nodes.loop_guard import make_loop_guard_node
from support_agent.agent.nodes.tool_executor import make_tool_executor_node
from support_agent.agent.prompts.context_builder import INTERNAL_NOTICE_PREFIX
from support_agent.agent.prompts.loader import load_system_prompt
from support_agent.agent.runtime.agent_runtime import AgentRuntime

LIMITS = TurnLimits(
    max_steps=6,
    max_tool_calls=5,
    max_repeated_calls=3,
    max_tool_failures=2,
    max_invalid_actions=2,
    token_budget=20_000,
    turn_timeout_seconds=45.0,
)


def build_runtime(llm, executor, *, limits: TurnLimits = LIMITS, timeout: float = 5.0):
    graph = build_graph(
        loop_guard=make_loop_guard_node(limits=limits),
        agent=make_agent_node(
            llm=llm, executor=executor, system_prompt=load_system_prompt(), window_turns=6
        ),
        tool_executor=make_tool_executor_node(executor=executor, limits=limits),
        fallback=fallback,
    )
    return AgentRuntime(
        graph=graph,
        turn_timeout_seconds=timeout,
        timeout_reply=fallback_reply(HaltReason.TIMEOUT),
        recursion_limit=50,
    )


async def go(runtime, message="hi", ctx=None):
    return await runtime.run_turn(
        turn_id="turn-1",
        user_message=message,
        history=(),
        tool_ctx=ctx or object(),
        today=date(2026, 12, 7),
    )


def order_call(n: int):
    return {"order_id": f"ORD-{n}"}


async def test_a_plain_reply_completes_the_turn(fx):
    llm = fx.llm(fx.reply("Hello!", prompt_tokens=100, completion_tokens=20, cost=2e-05))
    result = await go(build_runtime(llm, fx.executor()))

    assert result.status is TurnStatus.COMPLETED
    assert result.reply == "Hello!"
    assert result.halt_reason is None
    assert result.tool_steps == ()
    assert (result.steps, result.tool_calls) == (1, 0)
    assert (result.prompt_tokens, result.completion_tokens) == (100, 20)
    assert result.total_cost == pytest.approx(2e-05)


async def test_a_tool_call_then_a_reply(fx):
    observation = {"status": "ok", "data": {"status": "shipped"}}
    executor = fx.executor(responses={"get_order_status": observation})
    llm = fx.llm(
        fx.tool("get_order_status", {"order_id": "ORD-1"}, id="call_a"),
        fx.reply("ORD-1 has shipped."),
    )
    ctx = object()
    result = await go(build_runtime(llm, executor), "where is ORD-1?", ctx)

    assert result.status is TurnStatus.COMPLETED
    assert result.reply == "ORD-1 has shipped."
    (step,) = result.tool_steps
    assert step.call_id == "call_a"
    assert step.tool == "get_order_status"
    assert step.observation == observation
    assert (result.steps, result.tool_calls) == (2, 1)
    assert (result.prompt_tokens, result.completion_tokens) == (200, 40)
    assert executor.calls[0][1] is ctx  # identity reaches the tools only through the context

    second = llm.calls[1]["messages"]
    assert [m["role"] for m in second][-2:] == ["assistant", "tool"]
    assert second[-1]["tool_call_id"] == "call_a"
    assert second[-1]["content"].startswith("<tool_result")

    second = llm.calls[1]["messages"]
    assert [m["role"] for m in second][-2:] == ["assistant", "tool"]
    assert second[-1]["tool_call_id"] == "call_a"
    assert second[-1]["content"].startswith("<tool_result")


async def test_an_invalid_action_is_corrected_and_the_turn_recovers(fx):
    two_calls = fx.result(calls=[fx.call("list_orders", id="a"), fx.call("list_orders", id="b")])
    llm = fx.llm(two_calls, fx.reply("Here you go."))
    result = await go(build_runtime(llm, fx.executor()))

    assert result.status is TurnStatus.COMPLETED
    assert result.reply == "Here you go."
    assert result.steps == 2
    assert result.tool_steps == ()
    assert llm.calls[1]["messages"][-1]["content"].startswith(INTERNAL_NOTICE_PREFIX)


async def test_two_invalid_actions_in_a_row_halt_the_turn(fx):
    empty = fx.result(content=None)
    llm = fx.llm(empty, empty)  # a third call would exhaust the script and fail the test
    result = await go(build_runtime(llm, fx.executor()))

    assert result.status is TurnStatus.HALTED
    assert result.halt_reason is HaltReason.TOO_MANY_INVALID
    assert result.reply == fallback_reply(HaltReason.TOO_MANY_INVALID)
    assert result.steps == 2


async def test_the_same_call_three_times_halts_as_repeated(fx):
    same = {"order_id": "ORD-1"}
    llm = fx.llm(
        fx.tool("get_order_status", same, id="c1"),
        fx.tool("get_order_status", same, id="c2"),
        fx.tool("get_order_status", same, id="c3"),
    )
    executor = fx.executor()
    result = await go(build_runtime(llm, executor))

    assert result.status is TurnStatus.HALTED
    assert result.halt_reason is HaltReason.REPEATED_CALLS
    assert len(executor.calls) == 3
    assert len(result.tool_steps) == 3


async def test_the_sixth_tool_call_is_refused_before_it_runs(fx):
    llm = fx.llm(*[fx.tool("get_order_status", order_call(n), id=f"c{n}") for n in range(1, 7)])
    executor = fx.executor()
    result = await go(build_runtime(llm, executor))

    assert result.status is TurnStatus.HALTED
    assert result.halt_reason is HaltReason.MAX_TOOL_CALLS
    assert len(executor.calls) == 5
    assert (result.steps, result.tool_calls) == (6, 5)


async def test_the_step_limit_halts_the_turn(fx):
    limits = replace(LIMITS, max_steps=2)
    llm = fx.llm(*[fx.tool("get_order_status", order_call(n), id=f"c{n}") for n in (1, 2)])
    result = await go(build_runtime(llm, fx.executor(), limits=limits))

    assert result.halt_reason is HaltReason.MAX_STEPS
    assert result.steps == 2


async def test_two_failing_tool_calls_halt_the_turn(fx):
    failing = {"status": "error", "code": "TOOL_FAILED"}
    executor = fx.executor(responses={"get_order_status": failing})
    llm = fx.llm(*[fx.tool("get_order_status", order_call(n), id=f"c{n}") for n in (1, 2)])
    result = await go(build_runtime(llm, executor))

    assert result.halt_reason is HaltReason.TOOL_FAILURES
    assert result.tool_calls == 2


async def test_a_provider_failure_propagates_to_the_caller(fx):
    llm = fx.llm(LLMUnavailable("down"))
    with pytest.raises(LLMUnavailable):
        await go(build_runtime(llm, fx.executor()))


async def test_a_stray_timeout_error_is_not_mistaken_for_the_turn_deadline(fx):
    llm = fx.llm(TimeoutError("raised by something else"))
    with pytest.raises(TimeoutError):
        await go(build_runtime(llm, fx.executor(), timeout=5.0))


class HangsOnSecondCall:
    def __init__(self, first):
        self.first = first
        self.calls = 0

    async def complete(self, messages, tools=None, *, deadline=None):
        self.calls += 1
        if self.calls == 1:
            return self.first
        await asyncio.sleep(30)
        raise AssertionError("unreachable")


async def test_the_turn_deadline_halts_the_turn_and_keeps_partial_usage(fx):
    llm = HangsOnSecondCall(
        fx.tool("get_order_status", {"order_id": "ORD-1"}, prompt_tokens=100, completion_tokens=20)
    )
    result = await go(build_runtime(llm, fx.executor(), timeout=0.3))

    assert result.status is TurnStatus.HALTED
    assert result.halt_reason is HaltReason.TIMEOUT
    assert result.reply == fallback_reply(HaltReason.TIMEOUT)
    assert len(result.tool_steps) == 1  # the completed call is kept; nothing half-finished
    assert (result.steps, result.prompt_tokens, result.completion_tokens) == (1, 100, 20)
