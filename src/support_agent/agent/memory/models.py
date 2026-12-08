"""Plain data the memory package accepts. The service maps a turn result onto these."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from support_agent.agent.contracts.turn import TurnStatus

MessageRole = Literal["assistant", "tool"]  # the user message is written when the turn starts


@dataclass(frozen=True, slots=True)
class NewMessage:
    role: MessageRole
    content: str | None = None
    tool_calls: list[dict[str, Any]] | None = None  # assistant messages that called a tool
    tool_call_id: str | None = None  # tool messages: which call this answers
    tool_name: str | None = None


@dataclass(frozen=True, slots=True)
class TurnOutcome:
    status: TurnStatus
    halt_reason: str | None = None
    steps: int = 0
    tool_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_cost: float = 0.0
    messages: tuple[NewMessage, ...] = ()
