from __future__ import annotations

from datetime import date

import pytest
from pydantic import SecretStr

from support_agent.agent.bootstrap import build_gateway, build_runtime, recursion_limit, start_agent
from support_agent.agent.contracts.halt import HaltReason
from support_agent.agent.contracts.llm import LLMConfigError
from support_agent.agent.contracts.turn import TurnStatus
from support_agent.agent.guards.limits import TurnLimits
from support_agent.core.config import get_settings


async def run(stack, message="hi"):
    return await stack.runtime.run_turn(
        turn_id="turn-1",
        user_message=message,
        history=(),
        tool_ctx=object(),
        today=date(2026, 12, 7),
    )


async def test_the_wiring_builds_a_runtime_that_completes_a_turn(fx):
    stack = build_runtime(
        get_settings(), executor=fx.executor(), llm=fx.llm(fx.reply("Hello there!"))
    )
    result = await run(stack)
    assert result.status is TurnStatus.COMPLETED
    assert result.reply == "Hello there!"


async def test_the_worst_case_turn_fits_inside_the_recursion_limit(fx):
    settings = get_settings()
    # Every model call asks for a different tool call, until the tool limit refuses one.
    script = [
        fx.tool("get_order_status", {"order_id": f"ORD-{n}"}, id=f"c{n}")
        for n in range(settings.agent_max_tool_calls + 1)
    ]
    stack = build_runtime(settings, executor=fx.executor(), llm=fx.llm(*script))
    result = await run(stack)
    assert result.halt_reason is HaltReason.MAX_TOOL_CALLS


def test_the_stack_carries_what_the_service_records_on_each_turn(fx):
    settings = get_settings()
    stack = build_runtime(settings, executor=fx.executor(), llm=fx.llm())
    assert stack.model == settings.llm_model
    assert stack.prompt_version
    assert stack.history_window_turns == settings.history_window_turns
    assert stack.stale_after_seconds > settings.agent_turn_timeout_seconds


def test_the_recursion_limit_covers_every_model_call_of_a_turn():
    limits = TurnLimits.from_settings(get_settings())
    assert recursion_limit(limits) >= limits.max_steps * 3 + 2


async def test_start_agent_fails_fast_without_an_api_key():
    settings = get_settings().model_copy(update={"llm_api_key": SecretStr("")})
    with pytest.raises(LLMConfigError):
        await start_agent(settings)  # stops before any network call or connection is opened


def test_the_real_gateway_exposes_the_three_read_tools():
    names = {spec.name for spec in build_gateway(get_settings()).specs()}
    assert {"list_orders", "get_order_status", "track_shipment"} <= names
