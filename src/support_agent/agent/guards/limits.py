"""Per-turn limits and the snapshot the loop guard judges. Plain data, no logic."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from support_agent.core.config import Settings


@dataclass(frozen=True, slots=True)
class TurnLimits:
    max_steps: int
    max_tool_calls: int
    max_repeated_calls: int
    max_tool_failures: int
    max_invalid_actions: int
    token_budget: int
    turn_timeout_seconds: float

    @classmethod
    def from_settings(cls, settings: Settings) -> TurnLimits:
        return cls(
            max_steps=settings.agent_max_steps,
            max_tool_calls=settings.agent_max_tool_calls,
            max_repeated_calls=settings.agent_max_repeated_calls,
            max_tool_failures=settings.agent_max_tool_failures,
            max_invalid_actions=settings.agent_max_invalid_actions,
            token_budget=settings.agent_token_budget,
            turn_timeout_seconds=settings.agent_turn_timeout_seconds,
        )


@dataclass(frozen=True, slots=True)
class TurnProgress:
    """What has happened so far in this turn. Built by the graph, judged by the guard."""

    llm_calls: int = 0
    tool_calls: int = 0
    max_repeats: int = 0  # highest repeat count of any identical call (from the call ledger)
    tool_failures: int = 0  # observations with status "error"; denied/invalid do not count
    consecutive_invalid: int = 0
    tokens: int = 0  # prompt + completion so far
    elapsed_seconds: float = 0.0
