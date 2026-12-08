"""Loop guard node: runs before every model call and stops the turn if a limit is hit."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from support_agent.agent.contracts.state import TurnEnv, TurnState
from support_agent.agent.guards.limits import TurnLimits
from support_agent.agent.guards.loop_guard import check_limits
from support_agent.agent.nodes.progress import progress_from_state


def make_loop_guard_node(
    *, limits: TurnLimits, clock: Callable[[], float] = time.monotonic
) -> Callable[[TurnState, TurnEnv], Any]:
    async def loop_guard(state: TurnState, env: TurnEnv) -> dict[str, Any]:
        progress = progress_from_state(state, elapsed_seconds=clock() - env.started_at)
        return {"halt_reason": check_limits(progress, limits)}

    return loop_guard
