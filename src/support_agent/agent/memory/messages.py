"""Read-side message queries for the conversations API."""

from __future__ import annotations

from typing import Any, cast

from support_agent.core.db import agent_connection


async def list_messages(
    conversation_id: str,
    *,
    limit: int,
    before_id: int | None = None,
    include_tool: bool = False,
) -> list[dict[str, Any]]:
    """Return up to `limit + 1` messages, newest-first. Caller reverses to oldest→newest.

    A +1 row signals has_more. The cursor `before_id` is exclusive (`id < before_id`).
    """
    async with agent_connection() as conn:
        cur = await conn.execute(
            """
            SELECT id             AS id,
                   turn_id::text  AS turn_id,
                   role           AS role,
                   content        AS content,
                   tool_calls     AS tool_calls,
                   tool_call_id   AS tool_call_id,
                   tool_name      AS tool_name,
                   created_at     AS created_at
            FROM messages
            WHERE conversation_id = %(cid)s::uuid
              AND (%(before_id)s::bigint IS NULL OR id < %(before_id)s::bigint)
              AND (%(include_tool)s OR role IN ('user','assistant'))
            ORDER BY id DESC
            LIMIT %(limit_plus_one)s
            """,
            {
                "cid": conversation_id,
                "before_id": before_id,
                "include_tool": include_tool,
                "limit_plus_one": limit + 1,
            },
        )
        rows = await cur.fetchall()
    return [cast("dict[str, Any]", r) for r in rows]
