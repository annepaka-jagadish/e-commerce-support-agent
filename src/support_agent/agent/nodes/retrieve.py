"""Retrieve node: runs the pending retrieval and records the observation.

Mirrors the tool-executor node: same pending → execute → ToolStep → counters
pattern, so the model sees a standard OpenAI tool result. Retrieval failures
become observations (never halt the turn by themselves); a run of failures
trips the same `max_tool_failures` guard that tool failures do.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from support_agent.agent.contracts.actions import RetrieveAction
from support_agent.agent.contracts.halt import HaltReason
from support_agent.agent.contracts.messages import ToolStep
from support_agent.agent.contracts.state import TurnEnv, TurnState
from support_agent.agent.guards.limits import TurnLimits
from support_agent.agent.guards.loop_guard import can_run_tool
from support_agent.agent.nodes.progress import progress_from_state
from support_agent.agent.retrieval.action import RETRIEVE_TOOL_NAME
from support_agent.agent.retrieval.observation import render_observation
from support_agent.agent.retrieval.types import Retriever


def retrieve_key(action: RetrieveAction) -> str:
    """Fingerprint for the loop guard: canonical set, order-independent."""
    canon = sorted({q.strip().lower() for q in action.queries})
    return f"{RETRIEVE_TOOL_NAME}:{'|'.join(canon)}"


def make_retrieve_node(
    *,
    retriever: Retriever,
    limits: TurnLimits,
    clock: Callable[[], float] = time.monotonic,
) -> Callable[[TurnState, TurnEnv], Any]:
    async def retrieve(state: TurnState, env: TurnEnv) -> dict[str, Any]:
        pending = state["pending_retrieve"]
        if pending is None:
            raise RuntimeError("retrieve node ran without a pending retrieve action")

        progress = progress_from_state(state, elapsed_seconds=clock() - env.started_at)
        if not can_run_tool(progress, limits):
            return {"halt_reason": HaltReason.MAX_TOOL_CALLS, "pending_retrieve": None}

        bundle = await retriever.search(list(pending.queries))
        observation = render_observation(bundle)

        counts = dict(state["call_counts"])
        key = retrieve_key(pending)
        counts[key] = counts.get(key, 0) + 1
        step = ToolStep(
            call_id=pending.call_id,
            tool=RETRIEVE_TOOL_NAME,
            arguments={"queries": list(pending.queries)},
            observation=observation,
        )
        failed = bundle.status == "error"
        return {
            "items": [*state["items"], step],
            "pending_retrieve": None,
            "tool_calls": state["tool_calls"] + 1,
            "retrieve_calls": state["retrieve_calls"] + 1,
            "tool_failures": state["tool_failures"] + (1 if failed else 0),
            "call_counts": counts,
        }

    return retrieve
