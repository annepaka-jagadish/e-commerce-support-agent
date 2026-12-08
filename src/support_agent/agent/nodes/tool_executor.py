"""Tool node: runs the pending call through the executor and records the observation.

The sixth call (one beyond the limit) is refused before it reaches the tool layer. Repeated
identical calls are counted here by tool name and canonical arguments, for the loop guard.
Approval handling for high-impact writes will be added in this node by a later slice.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any

from support_agent.agent.contracts.actions import CallToolAction
from support_agent.agent.contracts.executor import ToolExecutor
from support_agent.agent.contracts.halt import HaltReason
from support_agent.agent.contracts.messages import ToolStep
from support_agent.agent.contracts.state import TurnEnv, TurnState
from support_agent.agent.guards.limits import TurnLimits
from support_agent.agent.guards.loop_guard import can_run_tool
from support_agent.agent.nodes.progress import progress_from_state


def call_key(action: CallToolAction) -> str:
    arguments = json.dumps(
        action.call.arguments, sort_keys=True, separators=(",", ":"), default=str
    )
    return f"{action.call.name}:{arguments}"


def make_tool_executor_node(
    *,
    executor: ToolExecutor,
    limits: TurnLimits,
    clock: Callable[[], float] = time.monotonic,
) -> Callable[[TurnState, TurnEnv], Any]:
    async def tool_executor(state: TurnState, env: TurnEnv) -> dict[str, Any]:
        pending = state["pending_call"]
        if pending is None:
            raise RuntimeError("tool node ran without a pending call")

        progress = progress_from_state(state, elapsed_seconds=clock() - env.started_at)
        if not can_run_tool(progress, limits):
            return {"halt_reason": HaltReason.MAX_TOOL_CALLS, "pending_call": None}

        observation = await executor.execute(pending.call, env.tool_ctx)

        counts = dict(state["call_counts"])
        key = call_key(pending)
        counts[key] = counts.get(key, 0) + 1
        step = ToolStep(
            call_id=pending.call_id,
            tool=pending.call.name,
            arguments=dict(pending.call.arguments),
            observation=observation,
        )
        failed = observation.get("status") == "error"
        return {
            "items": [*state["items"], step],
            "pending_call": None,
            "tool_calls": state["tool_calls"] + 1,
            "tool_failures": state["tool_failures"] + (1 if failed else 0),
            "call_counts": counts,
        }

    return tool_executor
