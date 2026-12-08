from __future__ import annotations

import json
from collections.abc import Sequence

import pytest

from support_agent.agent.contracts.llm import Message
from support_agent.agent.contracts.messages import HistoryTurn, Notice, ToolStep
from support_agent.agent.prompts.context_builder import INTERNAL_NOTICE_PREFIX, build_messages

SYSTEM = "SYSTEM PROMPT"


def build(
    user: str = "hi",
    history: Sequence[HistoryTurn] = (),
    items: Sequence[ToolStep | Notice] = (),
    window: int = 6,
) -> list[Message]:
    return build_messages(
        system=SYSTEM, history=history, user_message=user, items=items, window_turns=window
    )


def roles(messages: list[Message]) -> list[str]:
    return [m["role"] for m in messages]


def step(call_id: str = "call_1", order_id: str = "ORD-ABC12345") -> ToolStep:
    return ToolStep(
        call_id=call_id,
        tool="get_order_status",
        arguments={"order_id": order_id},
        observation={"status": "ok", "data": {"order_id": order_id, "status": "shipped"}},
    )


def assert_protocol_valid(messages: list[Message]) -> None:
    """Every assistant tool_calls message is followed by matching tool messages; none stray."""
    i = 0
    while i < len(messages):
        message = messages[i]
        assert message["role"] != "tool", f"stray tool message at {i}"
        calls = message.get("tool_calls") or []
        for offset, call in enumerate(calls, start=1):
            reply = messages[i + offset]
            assert reply["role"] == "tool"
            assert reply["tool_call_id"] == call["id"]
        i += 1 + len(calls)


def test_minimal_build_is_system_then_user() -> None:
    assert build("hello") == [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "hello"},
    ]


def test_history_is_replayed_as_plain_user_and_assistant_text() -> None:
    history = [HistoryTurn("hi", "Hello!"), HistoryTurn("order?", "Which one?")]
    messages = build("ORD-1", history)
    assert roles(messages) == ["system", "user", "assistant", "user", "assistant", "user"]
    assert [m["content"] for m in messages[1:]] == ["hi", "Hello!", "order?", "Which one?", "ORD-1"]


def test_a_failed_turn_contributes_only_its_user_message() -> None:
    messages = build("again?", [HistoryTurn("hi", "Hello!"), HistoryTurn("where is it")])
    assert roles(messages) == ["system", "user", "assistant", "user", "user"]


def test_history_never_contains_tool_messages() -> None:
    messages = build("x", [HistoryTurn("a", "b")] * 3)
    assert "tool" not in roles(messages)
    assert not any("tool_calls" in m for m in messages)


def test_window_keeps_only_the_most_recent_turns() -> None:
    history = [HistoryTurn(f"u{i}", f"a{i}") for i in range(10)]
    contents = [m["content"] for m in build("now", history, window=3)]
    assert contents == [SYSTEM, "u7", "a7", "u8", "a8", "u9", "a9", "now"]


def test_window_must_be_positive() -> None:
    with pytest.raises(ValueError):
        build(window=0)


def test_current_turn_replays_the_call_and_a_fenced_result() -> None:
    messages = build("where is ORD-ABC12345?", items=[step()])
    assert roles(messages) == ["system", "user", "assistant", "tool"]
    call = messages[2]["tool_calls"][0]
    assert call["id"] == "call_1"
    assert call["function"]["name"] == "get_order_status"
    assert json.loads(call["function"]["arguments"]) == {"order_id": "ORD-ABC12345"}
    assert messages[3]["tool_call_id"] == "call_1"
    assert messages[3]["content"].startswith('<tool_result tool="get_order_status" status="ok">')
    assert_protocol_valid(messages)


def test_notice_is_a_prefixed_user_message() -> None:
    messages = build("x", items=[Notice("Call exactly one tool.")])
    assert messages[-1] == {
        "role": "user",
        "content": INTERNAL_NOTICE_PREFIX + "Call exactly one tool.",
    }


def test_mixed_steps_and_notices_keep_the_protocol_valid() -> None:
    items = [step("a"), Notice("Be brief."), step("b", "ORD-2"), Notice("One tool at a time.")]
    messages = build("x", [HistoryTurn("h", "r")], items)
    assert_protocol_valid(messages)
    assert roles(messages).count("tool") == 2


def test_the_prefix_is_identical_across_calls_for_prompt_caching() -> None:
    history = [HistoryTurn("a", "b"), HistoryTurn("c", "d")]
    first = build("question one", history)
    second = build("a different question", history, [step(), Notice("n")])
    prefix = 1 + 2 * len(history)  # system + history
    assert json.dumps(first[:prefix]) == json.dumps(second[:prefix])


def test_inputs_are_not_mutated() -> None:
    history = [HistoryTurn("a", "b")]
    items: list[ToolStep | Notice] = [step()]
    build("x", history, items)
    assert history == [HistoryTurn("a", "b")]
    assert items == [step()]
