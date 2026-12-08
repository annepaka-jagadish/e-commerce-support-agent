from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from copy import deepcopy
from datetime import date
from types import SimpleNamespace
from typing import Any

import pytest

from support_agent.agent.contracts.llm import LLMResult, LLMToolCall, Usage
from support_agent.agent.contracts.messages import HistoryTurn
from support_agent.agent.contracts.state import TurnEnv


class FakeLLM:
    """Plays back scripted results (or raises scripted errors) and records what it was shown."""

    def __init__(self, script: Iterable[LLMResult | Exception]) -> None:
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None = None,
        *,
        deadline: float | None = None,
    ) -> LLMResult:
        self.calls.append(
            {"messages": deepcopy(list(messages)), "tools": tools, "deadline": deadline}
        )
        if not self.script:
            raise AssertionError("FakeLLM script exhausted")
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


class FakeExecutor:
    """Stands in for the tool layer. `responses` maps a tool name to a dict or a callable."""

    def __init__(
        self,
        names: Sequence[str] = ("get_order_status", "list_orders"),
        responses: dict[str, Any] | None = None,
    ) -> None:
        self.names = list(names)
        self.responses = responses or {}
        self.calls: list[tuple[Any, Any]] = []

    def tool_definitions(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": name,
                    "parameters": {"type": "object", "properties": {}},
                },
            }
            for name in self.names
        ]

    async def execute(self, call: Any, ctx: Any) -> dict[str, Any]:
        self.calls.append((call, ctx))
        response = self.responses.get(call.name, {"status": "ok", "tool": call.name, "data": {}})
        return response(call) if callable(response) else response


def make_result(
    content: str | None = None,
    calls: Sequence[LLMToolCall] = (),
    finish_reason: str | None = None,
    prompt_tokens: int = 100,
    completion_tokens: int = 20,
    cost: float = 1e-05,
) -> LLMResult:
    return LLMResult(
        content=content,
        tool_calls=tuple(calls),
        finish_reason=finish_reason or ("tool_calls" if calls else "stop"),
        usage=Usage(prompt_tokens, completion_tokens, cost),
        model="fake",
        latency_seconds=0.0,
    )


def make_call(
    name: str, arguments: dict[str, Any] | None = None, id: str = "call_1"
) -> LLMToolCall:
    return LLMToolCall(id=id, name=name, arguments=json.dumps(arguments or {}))


@pytest.fixture
def fx() -> SimpleNamespace:
    def env(
        user_message: str = "hi",
        history: Iterable[HistoryTurn] = (),
        started_at: float = 0.0,
        deadline: float = 1000.0,
    ) -> TurnEnv:
        return TurnEnv(
            user_message=user_message,
            history=tuple(history),
            tool_ctx=object(),  # type: ignore[arg-type]  # nodes only pass it through
            today=date(2026, 12, 7),
            started_at=started_at,
            deadline=deadline,
        )

    def tool(
        name: str, arguments: dict[str, Any] | None = None, id: str = "call_1", **usage: Any
    ) -> LLMResult:
        return make_result(calls=[make_call(name, arguments, id)], **usage)

    def reply(text: str, **kwargs: Any) -> LLMResult:
        return make_result(content=text, **kwargs)

    llm: Callable[..., FakeLLM] = lambda *script: FakeLLM(script)  # noqa: E731
    return SimpleNamespace(
        llm=llm,
        executor=FakeExecutor,
        result=make_result,
        call=make_call,
        tool=tool,
        reply=reply,
        env=env,
    )
