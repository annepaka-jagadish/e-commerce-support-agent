from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient

from support_agent.agent.contracts.chat import Caller
from support_agent.agent.contracts.streaming import StreamEvent
from support_agent.agent.memory import conversations, turns
from support_agent.agent.routes.deps import get_caller, get_chat_service
from support_agent.app.main import app
from support_agent.core.db import agent_connection


@pytest.fixture
async def make_user(_db_pool, _clean_users):
    async def _make(email: str = "route.user@example.com") -> str:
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
    async def _start(message: str = "hello") -> str:
        return await turns.start_turn(
            conversation_id=conversation_id,
            user_message=message,
            model="test-model",
            prompt_version="1",
            stale_after_seconds=300.0,
        )

    return _start


@pytest.fixture
def execute(_db_pool):
    async def _execute(sql: str, *params) -> None:
        async with agent_connection() as conn, conn.transaction():
            await conn.execute(sql, params)

    return _execute


@pytest.fixture
async def conv_client(_db_pool) -> AsyncIterator[AsyncClient]:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


@pytest.fixture
def as_user():
    def _set(uid: str) -> None:
        async def _get() -> Caller:
            return Caller(user_id=uid, ecom_customer_id=None)

        app.dependency_overrides[get_caller] = _get

    yield _set
    app.dependency_overrides.pop(get_caller, None)


class _FakeChatService:
    def __init__(self, events: list[StreamEvent], exc: BaseException | None = None) -> None:
        self._events = events
        self._exc = exc

    async def handle_stream(
        self, caller: Any, message: str, conversation_id: str | None = None
    ) -> AsyncIterator[StreamEvent]:
        if self._exc is not None:
            raise self._exc
        for event in self._events:
            yield event


@pytest.fixture
def stub_chat_service():
    def _stub(events: list[StreamEvent], exc: BaseException | None = None) -> None:
        fake = _FakeChatService(events, exc)

        async def _get() -> _FakeChatService:
            return fake

        app.dependency_overrides[get_chat_service] = _get

    yield _stub
    app.dependency_overrides.pop(get_chat_service, None)
