"""POST /chat. Thin on purpose: authenticate, call the service, shape the envelope."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from support_agent.agent.contracts.chat import Caller
from support_agent.agent.contracts.turn import TurnStatus
from support_agent.agent.routes.deps import get_caller, get_chat_service
from support_agent.agent.routes.schemas import ChatRequest, ChatResponse
from support_agent.agent.services.chat_service import ChatService

router = APIRouter()


@router.post("", response_model=ChatResponse)
async def chat(
    body: ChatRequest,
    caller: Annotated[Caller, Depends(get_caller)],
    service: Annotated[ChatService, Depends(get_chat_service)],
) -> ChatResponse:
    conversation_id = str(body.conversation_id) if body.conversation_id else None
    reply = await service.handle(caller, body.message, conversation_id)
    return ChatResponse(
        conversation_id=reply.conversation_id,
        turn_id=reply.turn_id,
        reply=reply.reply,
        status="halted" if reply.status is TurnStatus.HALTED else "completed",
        halt_reason=reply.halt_reason,
    )
