"""Read-side and delete operations for the conversations API.

Owns cursor encoding so the routes stay dumb. Wraps `memory.conversations`,
`memory.messages`, and `memory.turns`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from support_agent.agent.memory import conversations as convs_memory
from support_agent.agent.memory import messages as messages_memory
from support_agent.agent.memory import turns as turns_memory
from support_agent.agent.memory.pagination import (
    decode_conversation_cursor,
    decode_message_cursor,
    encode_conversation_cursor,
    encode_message_cursor,
)
from support_agent.core.errors import ConversationNotFound


@dataclass(frozen=True)
class Page:
    items: list[dict[str, Any]]
    next_cursor: str | None
    has_more: bool


class ConversationService:
    async def list_for_user(self, user_id: str, *, limit: int, cursor: str | None) -> Page:
        decoded = decode_conversation_cursor(cursor) if cursor else None
        rows = await convs_memory.list_conversations_for_user(user_id, limit=limit, cursor=decoded)
        has_more = len(rows) > limit
        items = rows[:limit]
        next_cursor = (
            encode_conversation_cursor(items[-1]["last_active_at"], items[-1]["id"])
            if has_more and items
            else None
        )
        return Page(items=items, next_cursor=next_cursor, has_more=has_more)

    async def get_for_user(
        self, user_id: str, conversation_id: str
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        row = await convs_memory.get_conversation_for_user(conversation_id, user_id)
        if row is None:
            raise ConversationNotFound()
        latest = await turns_memory.get_latest_turn(conversation_id)
        return row, latest

    async def list_messages_for_user(
        self,
        user_id: str,
        conversation_id: str,
        *,
        limit: int,
        cursor: str | None,
        include_tool: bool,
    ) -> Page:
        own = await convs_memory.get_conversation_for_user(conversation_id, user_id)
        if own is None:
            raise ConversationNotFound()
        before_id = decode_message_cursor(cursor) if cursor else None
        rows = await messages_memory.list_messages(
            conversation_id,
            limit=limit,
            before_id=before_id,
            include_tool=include_tool,
        )
        has_more = len(rows) > limit
        items = rows[:limit]
        next_cursor = encode_message_cursor(items[-1]["id"]) if has_more and items else None
        # newest-first here; the route reverses for display
        return Page(items=items, next_cursor=next_cursor, has_more=has_more)

    async def delete_for_user(self, user_id: str, conversation_id: str) -> list[str]:
        turn_ids = await convs_memory.delete_conversation(conversation_id, user_id)
        if turn_ids is None:
            raise ConversationNotFound()
        # Best-effort checkpoint cleanup is deliberately omitted here.
        # Orphaned checkpoint rows are a known janitor concern (slice 3 gap list).
        return turn_ids
