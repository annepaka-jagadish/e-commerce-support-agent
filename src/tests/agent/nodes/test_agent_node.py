from __future__ import annotations

import pytest

from support_agent.agent.contracts.actions import CallToolAction
from support_agent.agent.contracts.llm import LLMUnavailable
from support_agent.agent.contracts.messages import HistoryTurn, Notice, ToolStep
from support_agent.agent.contracts.state import initial_state
from support_agent.agent.nodes.agent import make_agent_node
from support_agent.agent.prompts.context_builder import INTERNAL_NOTICE_PREFIX
from support_agent.agent.prompts.loader import load_system_prompt


def node(fx, llm, window=6):
    return make_agent_node(
        llm=llm, executor=fx.executor(), system_prompt=load_system_prompt(), window_turns=window
    )


def apply(state, update):
    return {**state, **update}


async def test_a_text_reply_becomes_the_final_reply_and_usage_is_added(fx):
    llm = fx.llm(fx.reply("Hello!", prompt_tokens=100, completion_tokens=20, cost=2e-05))
    update = await node(fx, llm)(initial_state(), fx.env())

    assert update["final_reply"] == "Hello!"
    assert update["pending_call"] is None
    assert update["llm_calls"] == 1
    assert (update["prompt_tokens"], update["completion_tokens"]) == (100, 20)
    assert update["total_cost"] == pytest.approx(2e-05)
    assert update["consecutive_invalid"] == 0


async def test_usage_accumulates_on_top_of_earlier_calls(fx):
    state = {
        **initial_state(),
        "llm_calls": 2,
        "prompt_tokens": 300,
        "completion_tokens": 50,
        "total_cost": 1e-05,
    }
    llm = fx.llm(fx.reply("ok", prompt_tokens=100, completion_tokens=20, cost=1e-05))
    update = await node(fx, llm)(state, fx.env())

    assert update["llm_calls"] == 3
    assert (update["prompt_tokens"], update["completion_tokens"]) == (400, 70)
    assert update["total_cost"] == pytest.approx(2e-05)


async def test_the_model_is_shown_the_context_tools_and_deadline(fx):
    llm = fx.llm(fx.reply("ok"))
    env = fx.env("where is ORD-1?", history=[HistoryTurn("a", "b")], deadline=77.0)
    await node(fx, llm)(initial_state(), env)

    (sent,) = llm.calls
    system, *rest = sent["messages"]
    assert system["role"] == "system"
    assert "Monday, 7 December 2026" in system["content"]
    assert [m["content"] for m in rest] == ["a", "b", "where is ORD-1?"]
    assert [t["function"]["name"] for t in sent["tools"]] == ["get_order_status", "list_orders"]
    assert sent["deadline"] == 77.0


async def test_the_history_window_is_applied(fx):
    llm = fx.llm(fx.reply("ok"))
    history = [HistoryTurn(f"u{i}", f"a{i}") for i in range(10)]
    await node(fx, llm, window=2)(initial_state(), fx.env("now", history=history))

    contents = [m["content"] for m in llm.calls[0]["messages"][1:]]
    assert contents == ["u8", "a8", "u9", "a9", "now"]


async def test_a_tool_call_becomes_the_pending_call(fx):
    llm = fx.llm(fx.tool("get_order_status", {"order_id": "ORD-ABC12345"}, id="call_9"))
    update = await node(fx, llm)(initial_state(), fx.env())

    pending = update["pending_call"]
    assert isinstance(pending, CallToolAction)
    assert pending.call_id == "call_9"
    assert pending.call.arguments == {"order_id": "ORD-ABC12345"}
    assert update.get("final_reply") is None
    assert update["llm_calls"] == 1


async def test_an_invalid_action_adds_a_notice_and_counts(fx):
    two_calls = fx.result(calls=[fx.call("list_orders", id="a"), fx.call("list_orders", id="b")])
    state = initial_state()
    update = await node(fx, fx.llm(two_calls))(state, fx.env())

    assert update["pending_call"] is None
    assert update.get("final_reply") is None
    assert update["consecutive_invalid"] == 1
    (notice,) = update["items"]
    assert isinstance(notice, Notice)
    assert state["items"] == []  # the input state is not mutated


async def test_the_notice_is_shown_to_the_model_on_the_next_call(fx):
    llm = fx.llm(fx.result(content=None), fx.reply("Sorry about that."))
    agent = node(fx, llm)
    env = fx.env()

    state = apply(initial_state(), await agent(initial_state(), env))
    update = await agent(state, env)

    assert update["final_reply"] == "Sorry about that."
    last = llm.calls[1]["messages"][-1]
    assert last["role"] == "user"
    assert last["content"].startswith(INTERNAL_NOTICE_PREFIX)


async def test_a_valid_action_resets_the_invalid_streak(fx):
    state = {**initial_state(), "consecutive_invalid": 1}
    update = await node(fx, fx.llm(fx.reply("fine")))(state, fx.env())
    assert update["consecutive_invalid"] == 0


async def test_earlier_tool_steps_are_replayed_as_a_matched_fenced_pair(fx):
    step = ToolStep(
        call_id="call_1",
        tool="get_order_status",
        arguments={"order_id": "ORD-1"},
        observation={"status": "ok", "data": {"status": "shipped"}},
    )
    llm = fx.llm(fx.reply("It has shipped."))
    state = {**initial_state(), "items": [step]}
    await node(fx, llm)(state, fx.env("where is ORD-1?"))

    messages = llm.calls[0]["messages"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool"]
    assert messages[2]["tool_calls"][0]["id"] == messages[3]["tool_call_id"] == "call_1"
    assert messages[3]["content"].startswith("<tool_result")


async def test_a_provider_failure_propagates(fx):
    llm = fx.llm(LLMUnavailable("down"))
    with pytest.raises(LLMUnavailable):
        await node(fx, llm)(initial_state(), fx.env())
