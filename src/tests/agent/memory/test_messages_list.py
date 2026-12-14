from __future__ import annotations

import json

from support_agent.agent.memory.messages import list_messages
from support_agent.agent.memory.pagination import (
    decode_message_cursor,
    encode_message_cursor,
)


async def _insert(
    execute,
    cid: str,
    turn_id: str,
    role: str,
    content: str | None,
    *,
    tool_name: str | None = None,
    tool_calls: dict | None = None,
    tool_call_id: str | None = None,
) -> None:
    await execute(
        "INSERT INTO messages "
        "(conversation_id, turn_id, role, content, tool_calls, tool_call_id, tool_name) "
        "VALUES (%s::uuid, %s::uuid, %s, %s, %s::jsonb, %s, %s)",
        cid,
        turn_id,
        role,
        content,
        json.dumps(tool_calls) if tool_calls is not None else None,
        tool_call_id,
        tool_name,
    )


async def test_empty(conversation_id) -> None:
    assert await list_messages(conversation_id, limit=10) == []


async def test_default_filters_tool_messages(conversation_id, start, execute) -> None:
    turn_id = await start("hi")
    await _insert(execute, conversation_id, turn_id, "assistant", "hello!")
    await _insert(
        execute,
        conversation_id,
        turn_id,
        "tool",
        '{"ok":1}',
        tool_name="list_orders",
        tool_call_id="call_1",
    )
    rows = await list_messages(conversation_id, limit=10)
    roles = [r["role"] for r in rows]
    assert "tool" not in roles
    assert "user" in roles and "assistant" in roles


async def test_include_tool_returns_all(conversation_id, start, execute) -> None:
    turn_id = await start("hi")
    await _insert(execute, conversation_id, turn_id, "assistant", "hello!")
    await _insert(
        execute,
        conversation_id,
        turn_id,
        "tool",
        '{"ok":1}',
        tool_name="list_orders",
        tool_call_id="call_1",
    )
    rows = await list_messages(conversation_id, limit=10, include_tool=True)
    assert any(r["role"] == "tool" for r in rows)


async def test_pagination_newest_first_cursor(conversation_id, start, execute) -> None:
    turn_id = await start("hi")
    for i in range(4):
        await _insert(execute, conversation_id, turn_id, "assistant", f"msg {i}")
    page1 = await list_messages(conversation_id, limit=3, include_tool=True)
    assert len(page1) == 4  # 3 + 1
    cursor = decode_message_cursor(encode_message_cursor(page1[2]["id"]))
    page2 = await list_messages(conversation_id, limit=3, before_id=cursor, include_tool=True)
    assert page2 and all(r["id"] < page1[2]["id"] for r in page2)
