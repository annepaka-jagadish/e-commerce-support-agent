"""Conversation ownership. A conversation id is only usable by the user who owns it."""

from __future__ import annotations

from typing import Any, cast

from support_agent.core.db import agent_connection


async def create_conversation(user_id: str) -> str:
    async with agent_connection() as conn, conn.transaction():
        cur = await conn.execute(
            "INSERT INTO conversations (user_id) VALUES (%s) RETURNING id::text AS id",
            (user_id,),
        )
        row = cast("dict[str, Any]", await cur.fetchone())
    return str(row["id"])


async def is_owned_by(conversation_id: str, user_id: str) -> bool:
    """True only if the conversation exists AND belongs to this user.

    Missing and not-owned are deliberately indistinguishable to the caller.
    """
    async with agent_connection() as conn:
        cur = await conn.execute(
            "SELECT 1 FROM conversations WHERE id = %s AND user_id = %s",
            (conversation_id, user_id),
        )
        return await cur.fetchone() is not None
