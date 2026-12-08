"""One /chat request, end to end: ownership, turn lifecycle, the loop, persistence.

Free of HTTP and auth. The flow:

  1. resolve the conversation (create, or verify the caller owns it)
  2. start the turn: the user message is saved and committed before the loop runs
  3. load the history window and build the tool context (identity enters here only)
  4. run the loop
  5. finish the turn atomically: messages and totals together, then drop its checkpoint

Every failure ends the turn so the conversation is never left locked.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from typing import Protocol

from support_agent.agent.contracts.chat import Caller, ChatReply
from support_agent.agent.contracts.llm import LLMConfigError, LLMUnavailable
from support_agent.agent.contracts.result import TurnResult
from support_agent.agent.contracts.turn import TurnStatus
from support_agent.agent.memory import conversations, turns
from support_agent.agent.memory.history import load_history
from support_agent.agent.memory.models import NewMessage, TurnOutcome
from support_agent.agent.runtime.agent_runtime import AgentRuntime
from support_agent.agent.tools.context import ToolContext
from support_agent.agent.tools.ledger import CallLedger
from support_agent.core.errors import ConversationNotFound, ServiceUnavailable
from support_agent.core.logging import get_logger

log = get_logger()


class TurnCheckpoints(Protocol):
    async def delete_turn(self, turn_id: str) -> None: ...


def outcome_messages(result: TurnResult) -> tuple[NewMessage, ...]:
    """The rows a finished turn adds to history, in order: each tool exchange, then the reply."""
    messages: list[NewMessage] = []
    for step in result.tool_steps:
        arguments = json.dumps(step.arguments, ensure_ascii=False, separators=(",", ":"))
        messages.append(
            NewMessage(
                role="assistant",
                tool_calls=[
                    {
                        "id": step.call_id,
                        "type": "function",
                        "function": {"name": step.tool, "arguments": arguments},
                    }
                ],
            )
        )
        messages.append(
            NewMessage(
                role="tool",
                content=json.dumps(step.observation, ensure_ascii=False, default=str),
                tool_call_id=step.call_id,
                tool_name=step.tool,
            )
        )
    messages.append(NewMessage(role="assistant", content=result.reply))
    return tuple(messages)


class ChatService:
    def __init__(
        self,
        *,
        runtime: AgentRuntime,
        model: str,
        prompt_version: str,
        history_window_turns: int,
        stale_after_seconds: float,
        simulated_now: datetime,
        checkpoints: TurnCheckpoints | None = None,
    ) -> None:
        self._runtime = runtime
        self._model = model
        self._prompt_version = prompt_version
        self._window = history_window_turns
        self._stale_after = stale_after_seconds
        self._now = simulated_now
        self._checkpoints = checkpoints

    async def handle(
        self, caller: Caller, message: str, conversation_id: str | None = None
    ) -> ChatReply:
        conversation_id = await self._resolve_conversation(caller, conversation_id)
        turn_id = await turns.start_turn(
            conversation_id=conversation_id,
            user_message=message,
            model=self._model,
            prompt_version=self._prompt_version,
            stale_after_seconds=self._stale_after,
        )

        try:
            history = await load_history(conversation_id, limit=self._window)
            ctx = ToolContext(
                user_id=caller.user_id,
                ecom_customer_id=caller.ecom_customer_id,
                conversation_id=conversation_id,
                now=self._now,
                ledger=CallLedger(),
            )
            result = await self._runtime.run_turn(
                turn_id=turn_id,
                user_message=message,
                history=history,
                tool_ctx=ctx,
                today=self._now.date(),
            )
        except asyncio.CancelledError:
            await self._fail(turn_id, "cancelled")
            raise
        except LLMConfigError as exc:
            await self._fail(turn_id, "config_error")
            raise ServiceUnavailable() from exc
        except LLMUnavailable as exc:
            await self._fail(turn_id, "llm_error")
            raise ServiceUnavailable() from exc
        except Exception as exc:
            log.exception("chat.turn_crashed", turn_id=turn_id)
            await self._fail(turn_id, "internal_error")
            raise ServiceUnavailable() from exc

        await self._complete(turn_id, result)
        return ChatReply(
            conversation_id=conversation_id,
            turn_id=turn_id,
            reply=result.reply,
            status=result.status,
            halt_reason=result.halt_reason.value if result.halt_reason else None,
        )

    async def _resolve_conversation(self, caller: Caller, conversation_id: str | None) -> str:
        if conversation_id is None:
            return await conversations.create_conversation(caller.user_id)
        # Missing and not-owned are the same answer, so ids cannot be enumerated.
        if not await conversations.is_owned_by(conversation_id, caller.user_id):
            raise ConversationNotFound()
        return conversation_id

    async def _complete(self, turn_id: str, result: TurnResult) -> None:
        outcome = TurnOutcome(
            status=result.status,
            halt_reason=result.halt_reason.value if result.halt_reason else None,
            steps=result.steps,
            tool_calls=result.tool_calls,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            total_cost=result.total_cost,
            messages=outcome_messages(result),
        )
        try:
            await self._settle(turn_id, outcome)
        except Exception as exc:
            log.exception("chat.finish_failed", turn_id=turn_id)
            raise ServiceUnavailable() from exc

    async def _fail(self, turn_id: str, reason: str) -> None:
        """End a turn as failed. Never raises, so it cannot mask the error being handled."""
        outcome = TurnOutcome(status=TurnStatus.FAILED, halt_reason=reason)
        try:
            await self._settle(turn_id, outcome)
        except Exception:
            log.exception("chat.fail_write_failed", turn_id=turn_id, reason=reason)

    async def _settle(self, turn_id: str, outcome: TurnOutcome) -> None:
        # Shielded: a dropped client connection must not interrupt the final write.
        await asyncio.shield(asyncio.ensure_future(self._finish(turn_id, outcome)))

    async def _finish(self, turn_id: str, outcome: TurnOutcome) -> None:
        try:
            written = await turns.finish_turn(turn_id, outcome)
            if not written:
                log.warning("chat.turn_no_longer_active", turn_id=turn_id)
        finally:
            if self._checkpoints is not None:
                await self._checkpoints.delete_turn(turn_id)
