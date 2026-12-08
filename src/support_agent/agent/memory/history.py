"""Reads the history window the context builder needs.

Earlier turns come back as plain user/assistant text only. Tool calls and tool results are not
returned: they are never replayed into later turns. Only finished turns count; the running turn
(whose user message was just saved) is excluded by its status.
"""

from __future__ import annotations

from typing import Any, cast

from support_agent.agent.contracts.messages import HistoryTurn
from support_agent.core.db import agent_connection

_WINDOW = """
    SELECT u.content AS user_text, a.content AS assistant_text
    FROM agent_turns t
    JOIN LATERAL (
        SELECT content FROM messages
        WHERE turn_id = t.id AND role = 'user'
        ORDER BY id LIMIT 1
    ) u ON TRUE
    LEFT JOIN LATERAL (
        SELECT content FROM messages
        WHERE turn_id = t.id AND role = 'assistant'
          AND tool_calls IS NULL AND content IS NOT NULL
        ORDER BY id DESC LIMIT 1
    ) a ON TRUE
    WHERE t.conversation_id = %(conversation_id)s
      AND t.status IN ('completed', 'halted', 'failed')
    ORDER BY t.seq DESC
    LIMIT %(limit)s
"""


async def load_history(conversation_id: str, *, limit: int) -> list[HistoryTurn]:
    """The last `limit` finished turns, oldest first."""
    if limit < 1:
        raise ValueError("limit must be at least 1")
    async with agent_connection() as conn:
        cur = await conn.execute(_WINDOW, {"conversation_id": conversation_id, "limit": limit})
        rows = cast("list[dict[str, Any]]", await cur.fetchall())
    return [HistoryTurn(user=r["user_text"], assistant=r["assistant_text"]) for r in reversed(rows)]
