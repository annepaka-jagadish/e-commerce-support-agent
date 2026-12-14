"""The /chat wire format. The envelope is built by code; the model never produces it."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, field_validator

from support_agent.agent.contracts.halt import HaltReason
from support_agent.agent.contracts.turn import TurnStatus


class ChatRequest(BaseModel):
    # Identity is never read from the body: unknown fields (customer_id, user_id, ...) are rejected.
    model_config = ConfigDict(extra="forbid")

    message: str
    conversation_id: UUID | None = None

    @field_validator("message")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("message must not be blank")
        return value


class ChatResponse(BaseModel):
    conversation_id: str
    turn_id: str
    reply: str
    status: Literal["completed", "halted"]
    halt_reason: str | None = None


class ActiveTurnOut(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    id: UUID
    status: TurnStatus
    started_at: datetime


class TurnSummaryOut(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    id: UUID
    status: TurnStatus
    halt_reason: HaltReason | None
    started_at: datetime
    ended_at: datetime | None
    steps: int
    tool_calls: int


class ConversationSummaryOut(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    id: UUID
    title: str | None
    created_at: datetime
    last_active_at: datetime
    active_turn: ActiveTurnOut | None


class ConversationDetailOut(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    id: UUID
    title: str | None
    created_at: datetime
    last_active_at: datetime
    active_turn: ActiveTurnOut | None
    latest_turn: TurnSummaryOut | None


class ConversationListOut(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    items: list[ConversationSummaryOut]
    next_cursor: str | None
    has_more: bool


class MessageOut(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    id: int
    turn_id: UUID
    role: Literal["user", "assistant", "tool"]
    content: str | None
    tool_calls: list[dict[str, Any]] | None
    tool_call_id: str | None
    tool_name: str | None
    created_at: datetime


class MessageListOut(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    items: list[MessageOut]
    next_cursor: str | None
    has_more: bool
