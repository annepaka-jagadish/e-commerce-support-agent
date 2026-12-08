"""Fallback node: ends a halted turn with a fixed reply. No model call, no tool data."""

from __future__ import annotations

from typing import Any

from support_agent.agent.contracts.halt import HaltReason
from support_agent.agent.contracts.state import TurnEnv, TurnState
from support_agent.agent.guards.fallback_replies import fallback_reply


async def fallback(state: TurnState, env: TurnEnv) -> dict[str, Any]:
    reason = state["halt_reason"]
    if reason is None:
        raise RuntimeError("fallback ran without a halt reason")
    return {"final_reply": fallback_reply(HaltReason(reason))}
