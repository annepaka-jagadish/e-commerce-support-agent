"""FastAPI dependencies for the chat route: identity as plain values, and the service."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request

from support_agent.agent.contracts.chat import Caller
from support_agent.agent.services.chat_service import ChatService
from support_agent.agent.services.conversation_service import ConversationService
from support_agent.auth.deps import AuthenticatedUser, get_current_user
from support_agent.core.errors import ServiceUnavailable


def get_caller(user: Annotated[AuthenticatedUser, Depends(get_current_user)]) -> Caller:
    """The only place identity enters the agent: from the verified token, via the user row."""
    return Caller(user_id=user.user_id, ecom_customer_id=user.ecom_customer_id)


def get_chat_service(request: Request) -> ChatService:
    service = getattr(request.app.state, "chat_service", None)
    if not isinstance(service, ChatService):
        raise ServiceUnavailable()  # the app started without the agent
    return service


def get_conversation_service() -> ConversationService:
    return ConversationService()
