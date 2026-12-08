from __future__ import annotations

import pytest

from support_agent.agent.memory import conversations, turns
from support_agent.agent.memory.checkpointer import Checkpointer
from support_agent.core.config import get_settings
from support_agent.core.db import agent_connection


@pytest.fixture
async def make_user(_db_pool, _clean_users):
    async def _make(email: str = "mem.user@example.com") -> str:
        async with agent_connection() as conn, conn.transaction():
            cur = await conn.execute(
                "INSERT INTO users (email, password_hash) "
                "VALUES (%s, 'x') RETURNING id::text AS id",
                (email,),
            )
            row = await cur.fetchone()
        return str(row["id"])

    return _make


@pytest.fixture
async def user_id(make_user):
    return await make_user()


@pytest.fixture
async def conversation_id(user_id):
    return await conversations.create_conversation(user_id)


@pytest.fixture
def start(conversation_id):
    async def _start(message: str = "hello", *, conv: str | None = None, stale: float = 300.0):
        return await turns.start_turn(
            conversation_id=conv or conversation_id,
            user_message=message,
            model="test-model",
            prompt_version="1",
            stale_after_seconds=stale,
        )

    return _start


@pytest.fixture
def query(_db_pool):
    async def _query(sql: str, *params):
        async with agent_connection() as conn:
            cur = await conn.execute(sql, params)
            return await cur.fetchall()

    return _query


@pytest.fixture
def execute(_db_pool):
    async def _execute(sql: str, *params) -> None:
        async with agent_connection() as conn, conn.transaction():
            await conn.execute(sql, params)

    return _execute


@pytest.fixture
async def cp(_db_pool):
    checkpointer = await Checkpointer.open(get_settings().agent_db_url)
    await checkpointer.setup()
    yield checkpointer
    await checkpointer.close()
