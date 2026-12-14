from __future__ import annotations

import pytest

from support_agent.agent.memory.conversations import (
    create_conversation,
    delete_conversation,
    get_conversation_for_user,
    list_conversations_for_user,
)
from support_agent.agent.memory.pagination import (
    decode_conversation_cursor,
    encode_conversation_cursor,
)
from support_agent.core.errors import ConversationBusy


async def test_list_empty(user_id) -> None:
    # user_id fixture creates a user but the conversation_id fixture is NOT requested,
    # so this user has no conversations.
    assert await list_conversations_for_user(user_id, limit=10) == []


async def test_get_foreign_returns_none(user_id, conversation_id, make_user) -> None:
    other = await make_user("other.user@example.com")
    assert await get_conversation_for_user(conversation_id, other) is None


async def test_get_own_returns_row(user_id, conversation_id) -> None:
    row = await get_conversation_for_user(conversation_id, user_id)
    assert row is not None
    assert row["id"] == conversation_id
    assert row["active_turn_id"] is None


async def test_active_turn_visible(user_id, conversation_id, start) -> None:
    turn_id = await start()
    row = await get_conversation_for_user(conversation_id, user_id)
    assert row is not None
    assert row["active_turn_id"] == turn_id
    assert row["active_turn_status"] == "running"


async def test_list_ordering_and_cursor(user_id, conversation_id, start) -> None:
    c2 = await create_conversation(user_id)
    c3 = await create_conversation(user_id)
    # Bump the conversation_id's last_active_at so ordering != insertion order.
    await start()  # default conv=conversation_id

    page1 = await list_conversations_for_user(user_id, limit=2)
    assert len(page1) == 3  # 2 + 1 for has_more
    assert page1[0]["id"] == conversation_id
    assert page1[1]["id"] == c3
    assert page1[2]["id"] == c2

    cursor = decode_conversation_cursor(
        encode_conversation_cursor(page1[1]["last_active_at"], page1[1]["id"])
    )
    page2 = await list_conversations_for_user(user_id, limit=2, cursor=cursor)
    assert [r["id"] for r in page2] == [c2]


async def test_delete_empty_conversation(user_id, conversation_id) -> None:
    assert await delete_conversation(conversation_id, user_id) == []
    assert await get_conversation_for_user(conversation_id, user_id) is None


async def test_delete_foreign_returns_none(user_id, conversation_id, make_user) -> None:
    other = await make_user("other.user@example.com")
    assert await delete_conversation(conversation_id, other) is None


async def test_delete_returns_turn_ids(user_id, conversation_id, start, execute) -> None:
    turn_id = await start()
    # Flip the turn to a terminal status without going through finish_turn.
    await execute(
        "UPDATE agent_turns SET status='failed', halt_reason='test', ended_at=now() "
        "WHERE id = %s::uuid",
        turn_id,
    )
    ids = await delete_conversation(conversation_id, user_id)
    assert ids == [turn_id]


async def test_delete_with_active_turn_raises(user_id, conversation_id, start) -> None:
    await start()  # leaves it running
    with pytest.raises(ConversationBusy):
        await delete_conversation(conversation_id, user_id)


async def test_title_is_first_user_message(user_id, conversation_id, start) -> None:
    await start("Where is my order?")
    page = await list_conversations_for_user(user_id, limit=10)
    assert page[0]["title"] == "Where is my order?"


async def test_title_is_truncated_to_60_chars(user_id, conversation_id, start) -> None:
    await start("A" * 100)
    page = await list_conversations_for_user(user_id, limit=10)
    assert page[0]["title"] == "A" * 60


async def test_title_null_when_no_user_message(user_id, conversation_id) -> None:
    page = await list_conversations_for_user(user_id, limit=10)
    assert page[0]["title"] is None


async def test_title_null_when_message_is_whitespace(user_id, conversation_id, start) -> None:
    await start("   ")
    page = await list_conversations_for_user(user_id, limit=10)
    assert page[0]["title"] is None
