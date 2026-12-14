"""Read-side and delete routes for conversations."""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Response

from support_agent.agent.contracts.chat import Caller
from support_agent.agent.contracts.halt import HaltReason
from support_agent.agent.contracts.turn import TurnStatus
from support_agent.agent.routes.deps import get_caller, get_conversation_service
from support_agent.agent.routes.schemas import (
    ActiveTurnOut,
    ConversationDetailOut,
    ConversationListOut,
    ConversationSummaryOut,
    MessageListOut,
    MessageOut,
    TurnSummaryOut,
)
from support_agent.agent.services.conversation_service import ConversationService

router = APIRouter()


def _to_summary(row: dict) -> ConversationSummaryOut:
    return ConversationSummaryOut(
        id=UUID(row["id"]),
        title=row["title"],
        created_at=row["created_at"],
        last_active_at=row["last_active_at"],
        active_turn=(
            ActiveTurnOut(
                id=UUID(row["active_turn_id"]),
                status=TurnStatus(row["active_turn_status"]),
                started_at=row["active_turn_started_at"],
            )
            if row["active_turn_id"]
            else None
        ),
    )


def _to_turn_summary(row: dict) -> TurnSummaryOut:
    return TurnSummaryOut(
        id=UUID(row["id"]),
        status=TurnStatus(row["status"]),
        halt_reason=HaltReason(row["halt_reason"]) if row["halt_reason"] else None,
        started_at=row["started_at"],
        ended_at=row["ended_at"],
        steps=row["steps"],
        tool_calls=row["tool_calls"],
    )


def _to_message(row: dict) -> MessageOut:
    return MessageOut(
        id=row["id"],
        turn_id=UUID(row["turn_id"]),
        role=row["role"],
        content=row["content"],
        tool_calls=row["tool_calls"],
        tool_call_id=row["tool_call_id"],
        tool_name=row["tool_name"],
        created_at=row["created_at"],
    )


@router.get("", response_model=ConversationListOut)
async def list_conversations(
    caller: Annotated[Caller, Depends(get_caller)],
    service: Annotated[ConversationService, Depends(get_conversation_service)],
    limit: Annotated[int, Query(ge=1, le=50)] = 20,
    cursor: Annotated[str | None, Query()] = None,
) -> ConversationListOut:
    page = await service.list_for_user(caller.user_id, limit=limit, cursor=cursor)
    return ConversationListOut(
        items=[_to_summary(r) for r in page.items],
        next_cursor=page.next_cursor,
        has_more=page.has_more,
    )


@router.get("/{conversation_id}", response_model=ConversationDetailOut)
async def get_conversation(
    conversation_id: UUID,
    caller: Annotated[Caller, Depends(get_caller)],
    service: Annotated[ConversationService, Depends(get_conversation_service)],
) -> ConversationDetailOut:
    row, latest = await service.get_for_user(caller.user_id, str(conversation_id))
    summary = _to_summary(row)
    return ConversationDetailOut(
        id=summary.id,
        title=summary.title,
        created_at=summary.created_at,
        last_active_at=summary.last_active_at,
        active_turn=summary.active_turn,
        latest_turn=_to_turn_summary(latest) if latest else None,
    )


@router.get("/{conversation_id}/messages", response_model=MessageListOut)
async def list_messages(
    conversation_id: UUID,
    caller: Annotated[Caller, Depends(get_caller)],
    service: Annotated[ConversationService, Depends(get_conversation_service)],
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    cursor: Annotated[str | None, Query()] = None,
    include_tool: Annotated[bool, Query()] = False,
) -> MessageListOut:
    page = await service.list_messages_for_user(
        caller.user_id,
        str(conversation_id),
        limit=limit,
        cursor=cursor,
        include_tool=include_tool,
    )
    return MessageListOut(
        items=[_to_message(r) for r in reversed(page.items)],
        next_cursor=page.next_cursor,
        has_more=page.has_more,
    )


@router.delete("/{conversation_id}", status_code=204)
async def delete_conversation(
    conversation_id: UUID,
    caller: Annotated[Caller, Depends(get_caller)],
    service: Annotated[ConversationService, Depends(get_conversation_service)],
) -> Response:
    await service.delete_for_user(caller.user_id, str(conversation_id))
    return Response(status_code=204)
