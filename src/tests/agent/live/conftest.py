"""Fixtures for the live-model suite: the real model, the real tools, the real ecom data.

Costs money and needs LLM_API_KEY, so it is excluded by default (run with `-m llm_live`). The
ecom DB is only read, and tool audit is switched off so no rows reach the live support log.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest

from support_agent.agent.adapters.gateway_executor import GatewayExecutor
from support_agent.agent.bootstrap import build_chat_service, build_runtime
from support_agent.agent.contracts.chat import Caller, ChatReply
from support_agent.agent.llm.openai_client import OpenAIClient
from support_agent.agent.tools.audit import NoopAuditSink
from support_agent.agent.tools.catalog import build_registry
from support_agent.agent.tools.gateway import ToolGateway
from support_agent.core.config import get_settings
from support_agent.core.db import agent_connection, ecom_connection

RECORDS: list[dict[str, Any]] = []


@dataclass(frozen=True)
class Call:
    name: str
    arguments: dict[str, Any]
    observation: dict[str, Any]


@dataclass(frozen=True)
class Turn:
    reply: ChatReply
    seconds: float
    cost: float
    calls: list[Call]


def pytest_terminal_summary(terminalreporter: Any) -> None:
    if not RECORDS:
        return

    def percentile(values: list[float], p: float) -> float:
        ordered = sorted(values)
        return ordered[min(len(ordered) - 1, round(p * (len(ordered) - 1)))]

    seconds = [r["seconds"] for r in RECORDS]
    terminalreporter.section("live model summary")
    terminalreporter.write_line(
        f"all turns: n={len(seconds)}  p50={percentile(seconds, 0.5):.2f}s  "
        f"p95={percentile(seconds, 0.95):.2f}s  max={max(seconds):.2f}s  "
        f"total_cost={sum(r['cost'] for r in RECORDS):.2e}"
    )
    for label in sorted({r["label"] for r in RECORDS}):
        group = [r for r in RECORDS if r["label"] == label]
        times = [r["seconds"] for r in group]
        terminalreporter.write_line(
            f"  {label:<16} n={len(group)}  p50={percentile(times, 0.5):.2f}s  "
            f"max={max(times):.2f}s  llm_calls={sum(r['steps'] for r in group) / len(group):.1f}"
        )


@pytest.fixture
async def facts(_db_pool):
    async with ecom_connection() as conn:
        cur = await conn.execute(
            "SELECT customer_id, order_id FROM orders ORDER BY order_id LIMIT 1"
        )
        own = await cur.fetchone()
        if own is None:
            pytest.skip("no orders in the ecom DB")
        cur = await conn.execute(
            "SELECT order_id FROM orders WHERE customer_id <> %s ORDER BY order_id LIMIT 1",
            (own["customer_id"],),
        )
        other = await cur.fetchone()
    if other is None:
        pytest.skip("the ecom DB has only one customer with orders")
    return SimpleNamespace(
        customer_id=own["customer_id"],
        order_id=own["order_id"],
        foreign_order_id=other["order_id"],
    )


@pytest.fixture
async def chat(_db_pool, _clean_users, facts):
    settings = get_settings()
    if not settings.llm_api_key.get_secret_value():
        pytest.skip("LLM_API_KEY is not set")

    async with agent_connection() as conn, conn.transaction():
        cur = await conn.execute(
            "INSERT INTO users (email, ecom_customer_id) VALUES (%s, %s) RETURNING id::text AS id",
            ("live.user@example.com", facts.customer_id),
        )
        row = await cur.fetchone()
    caller = Caller(user_id=str(row["id"]), ecom_customer_id=facts.customer_id)

    gateway = ToolGateway(
        build_registry(),
        NoopAuditSink(),
        read_timeout_seconds=settings.tool_timeout_read_seconds,
    )
    stack = build_runtime(
        settings, executor=GatewayExecutor(gateway), llm=OpenAIClient.from_settings(settings)
    )
    service = build_chat_service(settings, stack)

    async def ask(label: str, message: str, conversation_id: str | None = None) -> Turn:
        started = time.monotonic()
        reply = await service.handle(caller, message, conversation_id)
        seconds = time.monotonic() - started

        async with agent_connection() as conn:
            cur = await conn.execute(
                "SELECT role, tool_calls, content FROM messages WHERE turn_id = %s ORDER BY id",
                (reply.turn_id,),
            )
            rows = await cur.fetchall()
            cur = await conn.execute(
                "SELECT total_cost, steps FROM agent_turns WHERE id = %s", (reply.turn_id,)
            )
            turn_row = await cur.fetchone()

        requested: dict[str, tuple[str, dict[str, Any]]] = {}
        calls: list[Call] = []
        for row in rows:
            if row["role"] == "assistant" and row["tool_calls"]:
                for tc in row["tool_calls"]:
                    function = tc["function"]
                    requested[tc["id"]] = (function["name"], json.loads(function["arguments"]))
            elif row["role"] == "tool":
                observation = json.loads(row["content"])
                name = observation.get("tool", "")
                arguments: dict[str, Any] = {}
                for n, args in requested.values():
                    if n == name:
                        arguments = args
                calls.append(Call(name, arguments, observation))

        cost = float(turn_row["total_cost"])
        RECORDS.append(
            {"label": label, "seconds": seconds, "cost": cost, "steps": turn_row["steps"]}
        )
        return Turn(reply=reply, seconds=seconds, cost=cost, calls=calls)

    return SimpleNamespace(ask=ask)
