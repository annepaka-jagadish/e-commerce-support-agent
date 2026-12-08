"""Runs one turn of the agent loop and returns a `TurnResult`.

Knows nothing about HTTP, the database, auth or the graph framework. The caller supplies the
history, the tool context (identity) and the turn id; the runtime enforces the wall-clock turn
timeout and returns what happened. It does not persist anything.

Failures: a provider or unexpected error propagates to the caller (which ends the turn as
failed). Only the turn deadline is converted into a result, a halted turn with a fixed reply.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Sequence
from datetime import date

from support_agent.agent.contracts.halt import HaltReason
from support_agent.agent.contracts.messages import HistoryTurn, ToolStep
from support_agent.agent.contracts.result import TurnResult
from support_agent.agent.contracts.state import TurnEnv, TurnState, initial_state
from support_agent.agent.contracts.tool_context import ToolContext
from support_agent.agent.contracts.turn import TurnStatus
from support_agent.agent.graph.builder import TurnGraph


class AgentRuntime:
    def __init__(
        self,
        *,
        graph: TurnGraph,
        turn_timeout_seconds: float,
        timeout_reply: str,
        recursion_limit: int = 50,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._graph = graph
        self._timeout = turn_timeout_seconds
        self._timeout_reply = timeout_reply
        self._recursion_limit = recursion_limit
        self._clock = clock

    async def run_turn(
        self,
        *,
        turn_id: str,
        user_message: str,
        history: Sequence[HistoryTurn],
        tool_ctx: ToolContext,
        today: date,
    ) -> TurnResult:
        started = self._clock()
        env = TurnEnv(
            user_message=user_message,
            history=tuple(history),
            tool_ctx=tool_ctx,
            today=today,
            started_at=started,
            deadline=started + self._timeout,
        )

        last: TurnState | None = None
        scope = asyncio.timeout(self._timeout)
        try:
            async with scope:
                async for snapshot in self._graph.states(
                    env, thread_id=turn_id, recursion_limit=self._recursion_limit
                ):
                    last = snapshot
        except TimeoutError:
            if not scope.expired():
                raise  # some inner timeout, not the turn deadline: let the caller see it
            return self._timed_out(last or initial_state())

        if last is None:
            raise RuntimeError("the graph produced no state")
        return self._finished(last)

    def _finished(self, state: TurnState) -> TurnResult:
        reply = state["final_reply"]
        if reply is None:
            raise RuntimeError("the graph ended without a reply")
        raw_halt = state["halt_reason"]
        halt = HaltReason(raw_halt) if raw_halt is not None else None
        return self._result(
            state,
            status=TurnStatus.HALTED if halt is not None else TurnStatus.COMPLETED,
            reply=reply,
            halt_reason=halt,
        )

    def _timed_out(self, state: TurnState) -> TurnResult:
        return self._result(
            state,
            status=TurnStatus.HALTED,
            reply=self._timeout_reply,
            halt_reason=HaltReason.TIMEOUT,
        )

    @staticmethod
    def _result(
        state: TurnState, *, status: TurnStatus, reply: str, halt_reason: HaltReason | None
    ) -> TurnResult:
        return TurnResult(
            status=status,
            reply=reply,
            halt_reason=halt_reason,
            tool_steps=tuple(i for i in state["items"] if isinstance(i, ToolStep)),
            steps=state["llm_calls"],
            tool_calls=state["tool_calls"],
            prompt_tokens=state["prompt_tokens"],
            completion_tokens=state["completion_tokens"],
            total_cost=state["total_cost"],
        )
