from __future__ import annotations

import pytest

from support_agent.agent.bootstrap import build_runtime
from support_agent.agent.contracts.chat import Caller
from support_agent.agent.services.chat_service import ChatService
from support_agent.core.config import get_settings
from support_agent.core.db import agent_connection


@pytest.fixture
def make_user(_db_pool, _clean_users):
    async def _make(email: str, ecom_customer_id: str | None = None) -> Caller:
        async with agent_connection() as conn, conn.transaction():
            cur = await conn.execute(
                "INSERT INTO users (email, ecom_customer_id) VALUES (%s, %s) "
                "RETURNING id::text AS id",
                (email, ecom_customer_id),
            )
            row = await cur.fetchone()
        return Caller(user_id=str(row["id"]), ecom_customer_id=ecom_customer_id)

    return _make


@pytest.fixture
async def caller(make_user):
    return await make_user("chat.user@example.com", "CUS-TEST01")


@pytest.fixture
def query(_db_pool):
    async def _query(sql: str, *params):
        async with agent_connection() as conn:
            cur = await conn.execute(sql, params)
            return await cur.fetchall()

    return _query


class RecordingCheckpoints:
    def __init__(self) -> None:
        self.deleted: list[str] = []

    async def delete_turn(self, turn_id: str) -> None:
        self.deleted.append(turn_id)


@pytest.fixture
def checkpoints():
    return RecordingCheckpoints()


@pytest.fixture
def make_service(fx, checkpoints):
    def _make(llm, executor=None) -> ChatService:
        settings = get_settings()
        stack = build_runtime(settings, executor=executor or fx.executor(), llm=llm)
        return ChatService(
            runtime=stack.runtime,
            model=stack.model,
            prompt_version=stack.prompt_version,
            history_window_turns=stack.history_window_turns,
            stale_after_seconds=stack.stale_after_seconds,
            simulated_now=settings.simulated_now,
            checkpoints=checkpoints,
        )

    return _make
