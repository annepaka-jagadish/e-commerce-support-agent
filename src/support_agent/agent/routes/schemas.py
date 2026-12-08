"""The /chat wire format. The envelope is built by code; the model never produces it."""

from __future__ import annotations

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, field_validator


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
