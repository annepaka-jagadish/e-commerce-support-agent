"""What a finished turn hands back to the caller. Plain data; the runtime never persists it."""

from __future__ import annotations

from dataclasses import dataclass

from support_agent.agent.contracts.halt import HaltReason
from support_agent.agent.contracts.messages import ToolStep
from support_agent.agent.contracts.turn import TurnStatus


@dataclass(frozen=True, slots=True)
class TurnResult:
    status: TurnStatus  # COMPLETED, or HALTED when the loop guard stopped the turn
    reply: str  # the model's reply, or the fixed fallback
    halt_reason: HaltReason | None
    tool_steps: tuple[ToolStep, ...]  # completed tool calls only; notices are never included
    steps: int  # model calls made
    tool_calls: int
    prompt_tokens: int
    completion_tokens: int
    total_cost: float
