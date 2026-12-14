"""Conversation ownership. A conversation id is only usable by the user who owns it."""

from datetime import datetime
from typing import Any, cast

from support_agent.core.db import agent_connection
from support_agent.core.errors import ConversationBusy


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


async def list_conversations_for_user(
    user_id: str,
    *,
    limit: int,
    cursor: tuple[datetime, str] | None = None,
) -> list[dict[str, Any]]:
    """Newest-active first. Returns up to `limit + 1` rows; caller trims and sets has_more."""
    cursor_ts, cursor_id = cursor if cursor else (None, None)
    async with agent_connection() as conn:
        cur = await conn.execute(
            """
            SELECT c.id::text       AS id,
                   c.created_at     AS created_at,
                   c.last_active_at AS last_active_at,
                   NULLIF(LEFT(TRIM((
                     SELECT m.content FROM messages m
                     WHERE m.conversation_id = c.id AND m.role = 'user'
                     ORDER BY m.id ASC
                     LIMIT 1
                   )), 60), '')     AS title,
                   t.id::text       AS active_turn_id,
                   t.status         AS active_turn_status,
                   t.started_at     AS active_turn_started_at
            FROM conversations c
            LEFT JOIN agent_turns t
              ON t.conversation_id = c.id
             AND t.status IN ('running','awaiting_approval')
            WHERE c.user_id = %(user_id)s::uuid
              AND (
                    %(cursor_ts)s::timestamptz IS NULL
                 OR c.last_active_at < %(cursor_ts)s::timestamptz
                 OR (c.last_active_at = %(cursor_ts)s::timestamptz
                     AND c.id > %(cursor_id)s::uuid)
              )
            ORDER BY c.last_active_at DESC, c.id ASC
            LIMIT %(limit_plus_one)s
            """,
            {
                "user_id": user_id,
                "cursor_ts": cursor_ts,
                "cursor_id": cursor_id,
                "limit_plus_one": limit + 1,
            },
        )
        rows = await cur.fetchall()
    return [cast("dict[str, Any]", r) for r in rows]


async def get_conversation_for_user(conversation_id: str, user_id: str) -> dict[str, Any] | None:
    """Conversation row plus active-turn summary, or None if missing/foreign."""
    async with agent_connection() as conn:
        cur = await conn.execute(
            """
            SELECT c.id::text       AS id,
                   NULLIF(LEFT(TRIM((
                     SELECT m.content FROM messages m
                     WHERE m.conversation_id = c.id AND m.role = 'user'
                     ORDER BY m.id ASC
                     LIMIT 1
                   )), 60), '')     AS title,
                   c.created_at     AS created_at,
                   c.last_active_at AS last_active_at,
                   t.id::text       AS active_turn_id,
                   t.status         AS active_turn_status,
                   t.started_at     AS active_turn_started_at
            FROM conversations c
            LEFT JOIN agent_turns t
              ON t.conversation_id = c.id
             AND t.status IN ('running','awaiting_approval')
            WHERE c.id = %(cid)s::uuid
              AND c.user_id = %(uid)s::uuid
            """,
            {"cid": conversation_id, "uid": user_id},
        )
        row = await cur.fetchone()
    return cast("dict[str, Any] | None", row)


async def delete_conversation(conversation_id: str, user_id: str) -> list[str] | None:
    """Delete a conversation with explicit child deletes (no FK-cascade assumption).

    - None    -> not found or foreign
    - [..]    -> deleted; caller cleans checkpoint rows for these turn ids (best-effort)
        Raises ConversationBusy if an active turn is present.
    """
    async with agent_connection() as conn, conn.transaction():
        cur = await conn.execute(
            """
            SELECT c.id::text AS id,
                   EXISTS (
                     SELECT 1 FROM agent_turns t
                     WHERE t.conversation_id = c.id
                       AND t.status IN ('running','awaiting_approval')
                   ) AS has_active
            FROM conversations c
            WHERE c.id = %(cid)s::uuid
              AND c.user_id = %(uid)s::uuid
            FOR UPDATE OF c
            """,
            {"cid": conversation_id, "uid": user_id},
        )
        row = cast("dict[str, Any] | None", await cur.fetchone())
        if row is None:
            return None
        if row["has_active"]:
            raise ConversationBusy()

        cur = await conn.execute(
            "SELECT id::text AS id FROM agent_turns WHERE conversation_id = %(cid)s::uuid",
            {"cid": conversation_id},
        )
        turn_rows = cast("list[dict[str, Any]]", await cur.fetchall())
        turn_ids = [str(r["id"]) for r in turn_rows]

        await conn.execute(
            "DELETE FROM messages WHERE conversation_id = %(cid)s::uuid",
            {"cid": conversation_id},
        )
        await conn.execute(
            "DELETE FROM agent_turns WHERE conversation_id = %(cid)s::uuid",
            {"cid": conversation_id},
        )
        await conn.execute(
            "DELETE FROM conversations WHERE id = %(cid)s::uuid",
            {"cid": conversation_id},
        )
    return turn_ids
