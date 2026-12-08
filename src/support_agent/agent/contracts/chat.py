"""Plain data crossing the chat service boundary. No HTTP, no framework types."""

from __future__ import annotations

from dataclasses import dataclass

from support_agent.agent.contracts.turn import TurnStatus


@dataclass(frozen=True, slots=True)
class Caller:
    """The authenticated user, as plain values. Built by the route from `get_current_user`."""

    user_id: str
    ecom_customer_id: str | None


@dataclass(frozen=True, slots=True)
class ChatReply:
    conversation_id: str
    turn_id: str
    reply: str
    status: TurnStatus  # COMPLETED or HALTED
    halt_reason: str | None
