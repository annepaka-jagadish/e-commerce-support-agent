"""Agent node with retrieval wired: tool spec appended, RetrieveAction routed."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any
from unittest.mock import MagicMock

from support_agent.agent.contracts.llm import LLMResult, LLMToolCall, Usage
from support_agent.agent.contracts.state import TurnEnv, initial_state
from support_agent.agent.nodes.agent import make_agent_node
from support_agent.agent.retrieval.action import RETRIEVE_TOOL_NAME
from support_agent.agent.tools.context import ToolContext


class FakeExecutor:
    def __init__(self, tools: tuple[dict[str, Any], ...] = ()) -> None:
        self._tools = list(tools)

    def tool_definitions(self) -> list[dict[str, Any]]:
        return list(self._tools)

    async def execute(self, *_: Any, **__: Any) -> dict[str, Any]:
        return {"status": "ok", "tool": "x", "data": {}}


class FakeLLM:
    def __init__(self, result: LLMResult) -> None:
        self.result = result
        self.seen_tools: list[list[dict[str, Any]]] = []

    async def complete(self, messages, tools=None, *, deadline=None) -> LLMResult:
        self.seen_tools.append(list(tools or []))
        return self.result


class FakePrompt:
    def render(self, _today) -> str:
        return "sys"


def _env() -> TurnEnv:
    return TurnEnv(
        user_message="hi",
        history=(),
        tool_ctx=MagicMock(spec=ToolContext),
        today=datetime.now(UTC).date(),
        started_at=0.0,
        deadline=1000.0,
    )


def _result(name: str, args: str) -> LLMResult:
    return LLMResult(
        content=None,
        tool_calls=(LLMToolCall(id="c1", name=name, arguments=args),),
        finish_reason="stop",
        usage=Usage(),
        model="m",
        latency_seconds=0.0,
    )


def test_retrieve_tool_spec_added_when_configured() -> None:
    llm = FakeLLM(_result("retrieve", '{"queries": ["return"]}'))
    node = make_agent_node(
        llm=llm,
        executor=FakeExecutor(({"type": "function", "function": {"name": "list_orders"}},)),
        system_prompt=FakePrompt(),
        window_turns=2,
        retrieval_tool_name=RETRIEVE_TOOL_NAME,
    )
    asyncio.run(node(initial_state(), _env()))
    sent = llm.seen_tools[0]
    names = [t["function"]["name"] for t in sent]
    assert "list_orders" in names
    assert "retrieve" in names


def test_retrieve_tool_spec_absent_when_not_configured() -> None:
    llm = FakeLLM(_result("list_orders", "{}"))
    node = make_agent_node(
        llm=llm,
        executor=FakeExecutor(({"type": "function", "function": {"name": "list_orders"}},)),
        system_prompt=FakePrompt(),
        window_turns=2,
    )
    asyncio.run(node(initial_state(), _env()))
    names = [t["function"]["name"] for t in llm.seen_tools[0]]
    assert "retrieve" not in names


def test_retrieve_action_sets_pending_retrieve() -> None:
    llm = FakeLLM(_result("retrieve", '{"queries": ["a", "b"]}'))
    node = make_agent_node(
        llm=llm,
        executor=FakeExecutor(),
        system_prompt=FakePrompt(),
        window_turns=2,
        retrieval_tool_name=RETRIEVE_TOOL_NAME,
    )
    out = asyncio.run(node(initial_state(), _env()))
    assert out["pending_retrieve"] is not None
    assert out["pending_retrieve"].queries == ("a", "b")
    assert out["pending_call"] is None


def test_invalid_retrieve_arguments_become_notice() -> None:
    llm = FakeLLM(_result("retrieve", '{"queries": []}'))
    node = make_agent_node(
        llm=llm,
        executor=FakeExecutor(),
        system_prompt=FakePrompt(),
        window_turns=2,
        retrieval_tool_name=RETRIEVE_TOOL_NAME,
    )
    out = asyncio.run(node(initial_state(), _env()))
    assert out["pending_retrieve"] is None
    assert out["consecutive_invalid"] == 1
    assert len(out["items"]) == 1
