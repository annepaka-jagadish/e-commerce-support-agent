from __future__ import annotations

import uuid

from support_agent.agent.memory import conversations


async def test_a_created_conversation_is_owned_by_its_creator(user_id, conversation_id):
    assert await conversations.is_owned_by(conversation_id, user_id)


async def test_another_users_conversation_is_not_owned(make_user, conversation_id):
    stranger = await make_user("stranger@example.com")
    assert not await conversations.is_owned_by(conversation_id, stranger)


async def test_an_unknown_conversation_is_not_owned(user_id):
    assert not await conversations.is_owned_by(str(uuid.uuid4()), user_id)
