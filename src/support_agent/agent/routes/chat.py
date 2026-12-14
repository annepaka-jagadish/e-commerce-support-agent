"""POST /chat. Thin on purpose: authenticate, call the service, shape the envelope."""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterator
from typing import Annotated, cast

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from support_agent.agent.contracts.chat import Caller
from support_agent.agent.contracts.streaming import StreamEvent
from support_agent.agent.contracts.turn import TurnStatus
from support_agent.agent.routes.deps import get_caller, get_chat_service
from support_agent.agent.routes.schemas import ChatRequest, ChatResponse
from support_agent.agent.routes.sse import encode_sse
from support_agent.agent.services.chat_service import ChatService
from support_agent.core.errors import ConversationBusy, ConversationNotFound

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


_SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",
}


@router.post("/stream")
async def chat_stream(
    body: ChatRequest,
    caller: Annotated[Caller, Depends(get_caller)],
    service: Annotated[ChatService, Depends(get_chat_service)],
) -> StreamingResponse:
    """Same input as /chat, but streams the reply as SSE.

    Pre-yield errors (unknown conversation, busy) become real HTTP errors
    (404 / 409) because the first event is awaited before opening the stream.
    Failures after the first event become `event: error` frames.
    """
    conversation_id = str(body.conversation_id) if body.conversation_id else None
    agen = cast(
        AsyncGenerator[StreamEvent, None],
        service.handle_stream(caller, body.message, conversation_id),
    )
    try:
        first = await agen.__anext__()
    except StopAsyncIteration:
        # Contract violation — handle_stream always yields TurnStarted first.
        await agen.aclose()
        return StreamingResponse(iter(()), media_type="text/event-stream", headers=_SSE_HEADERS)
    except (ConversationNotFound, ConversationBusy):
        await agen.aclose()
        raise

    async def _body() -> AsyncIterator[str]:
        try:
            yield encode_sse(first)
            async for event in agen:
                yield encode_sse(event)
        finally:
            await agen.aclose()

    return StreamingResponse(_body(), media_type="text/event-stream", headers=_SSE_HEADERS)
