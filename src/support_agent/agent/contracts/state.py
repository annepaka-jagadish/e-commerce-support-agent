"""State of one turn, and the environment it runs in.

`TurnState` is what a checkpointer would persist: progress only, plain values. `TurnEnv` is
supplied fresh by trusted code every time the turn runs and is never checkpointed: it carries the
user's message, the history window and the `ToolContext` (identity). Nothing identity-related
ever lives in state, and the model never sees either object directly.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import TypedDict

from support_agent.agent.contracts.actions import CallToolAction, RetrieveAction
from support_agent.agent.contracts.halt import HaltReason
from support_agent.agent.contracts.messages import HistoryTurn, TurnItem
from support_agent.agent.tools.context import ToolContext


class TurnState(TypedDict):
    items: list[TurnItem]  # tool steps and corrective notices so far, in order
    pending_call: CallToolAction | None  # set by the agent node, consumed by the tool node
    pending_retrieve: RetrieveAction | None  # set by the agent node, consumed by the retrieve node
    final_reply: str | None  # set when the turn is done (model reply or fallback)
    halt_reason: HaltReason | None  # set when the loop guard (or the tool node) stops the turn
    llm_calls: int
    tool_calls: int  # gateway tool calls; retrieval calls add to this too (shared budget)
    retrieve_calls: int  # retrievals only, for observability; not a separate budget
    tool_failures: int  # observations with status "error"
    consecutive_invalid: int
    prompt_tokens: int
    completion_tokens: int
    total_cost: float
    call_counts: dict[str, int]  # canonical call key -> times made this turn


def initial_state() -> TurnState:
    return TurnState(
        items=[],
        pending_call=None,
        pending_retrieve=None,
        final_reply=None,
        halt_reason=None,
        llm_calls=0,
        tool_calls=0,
        retrieve_calls=0,
        tool_failures=0,
        consecutive_invalid=0,
        prompt_tokens=0,
        completion_tokens=0,
        total_cost=0.0,
        call_counts={},
    )


@dataclass(frozen=True, slots=True)
class TurnEnv:
    user_message: str
    history: Sequence[HistoryTurn]
    tool_ctx: ToolContext
    today: date  # from SIMULATED_NOW, never the real clock
    started_at: float  # time.monotonic() when the turn began
    deadline: float  # time.monotonic() value after which the turn must stop
