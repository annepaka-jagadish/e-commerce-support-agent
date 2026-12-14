"""Live: proves the agent chooses retrieval for a policy question.

Opt-in via `-m llm_live`. Requires Airouter (LLM + embeddings) and local Qdrant.
Uses a fake ToolExecutor so a live DB is not needed; only the LLM and retriever are real.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import Any
from unittest.mock import MagicMock

import pytest

from support_agent.agent.bootstrap import build_runtime
from support_agent.agent.contracts.messages import ToolStep
from support_agent.agent.contracts.state import TurnEnv
from support_agent.agent.retrieval.bootstrap import build_retriever
from support_agent.agent.tools.context import ToolContext
from support_agent.core.config import get_settings

pytestmark = pytest.mark.llm_live


class _StaticExecutor:
    """Fake executor: exposes production tool names without a live gateway."""

    _NAMES = ("list_orders", "get_order_status", "track_shipment")

    def tool_definitions(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": f"{name} (test stub)",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
            for name in self._NAMES
        ]

    async def execute(self, *_: Any, **__: Any) -> dict[str, Any]:
        # If the model calls a real tool instead of retrieve, return a benign stub
        # so the test fails on the informative retrieve_steps assertion, not on a crash.
        return {"status": "ok", "tool": "stub", "data": {"note": "test stub, no DB"}}


def _env(user_message: str) -> TurnEnv:
    now = time.monotonic()
    return TurnEnv(
        user_message=user_message,
        history=(),
        tool_ctx=MagicMock(spec=ToolContext),
        today=datetime.now(UTC).date(),
        started_at=now,
        deadline=now + 60.0,
    )


async def _drain(runtime: Any, env: TurnEnv, thread_id: str) -> dict[str, Any]:
    last: dict[str, Any] = {}
    async for snap in runtime._graph.states(env, thread_id=thread_id, recursion_limit=30):
        last = snap
    return last


async def test_agent_chooses_retrieval_for_return_window() -> None:
    settings = get_settings()
    stack = build_runtime(
        settings,
        executor=_StaticExecutor(),
        retriever=build_retriever(settings),
    )
    final = await _drain(stack.runtime, _env("what is your return window?"), "live-retrieve")

    assert final["final_reply"], "model produced no reply"

    retrieve_steps = [
        item for item in final["items"] if isinstance(item, ToolStep) and item.tool == "retrieve"
    ]
    assert retrieve_steps, (
        "model did not choose retrieval; item types so far: "
        f"{[type(i).__name__ for i in final['items']]}"
    )

    obs = retrieve_steps[0].observation
    assert obs["status"] in {"ok", "partial"}, f"retrieval status: {obs['status']}"
    assert obs["passages"], "retrieval returned no passages"
    print(f"\n[queries] {retrieve_steps[0].arguments['queries']}")
    top_title = obs["passages"][0]["title"]
    print(f"\n[top passage] {top_title}")
