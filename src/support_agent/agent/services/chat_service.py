"""ChatService: turn lifecycle orchestration for /chat and /chat/stream."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Protocol

from support_agent.agent.contracts.chat import Caller, ChatReply
from support_agent.agent.contracts.llm import LLMConfigError, LLMUnavailable
from support_agent.agent.contracts.result import TurnResult
from support_agent.agent.contracts.streaming import (
    Final,
    StreamError,
    StreamEvent,
    TurnStarted,
)
from support_agent.agent.contracts.turn import TurnStatus
from support_agent.agent.memory import conversations, turns
from support_agent.agent.memory.history import load_history
from support_agent.agent.memory.models import NewMessage, TurnOutcome
from support_agent.agent.runtime.agent_runtime import AgentRuntime
from support_agent.agent.runtime.replay import replay_text_iter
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


def _build_outcome(result: TurnResult) -> TurnOutcome:
    return TurnOutcome(
        status=result.status,
        halt_reason=result.halt_reason.value if result.halt_reason else None,
        steps=result.steps,
        tool_calls=result.tool_calls,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        total_cost=result.total_cost,
        messages=outcome_messages(result),
    )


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
        self,
        caller: Caller,
        message: str,
        conversation_id: str | None = None,
    ) -> ChatReply:
        conv_id = await self._resolve_conversation(caller.user_id, conversation_id)
        turn_id = await self._start_turn(conv_id, message)
        try:
            result = await self._run_turn(caller, conv_id, message, turn_id)
        except asyncio.CancelledError:
            await self._finish_safely(turn_id, _failed("cancelled"))
            await self._delete_checkpoint(turn_id)
            raise
        except Exception as exc:
            halt = _halt_from_exc(exc)
            await self._finish_safely(turn_id, _failed(halt))
            await self._delete_checkpoint(turn_id)
            raise _http_error_for(halt, exc) from exc
        await self._finish_safely(turn_id, _build_outcome(result))
        await self._delete_checkpoint(turn_id)
        if result.status is TurnStatus.FAILED:
            halt = str(result.halt_reason or "internal_error")
            raise _http_error_for(halt, None)
        return self._to_reply(result, turn_id, conv_id)

    async def handle_stream(
        self,
        caller: Caller,
        message: str,
        conversation_id: str | None = None,
    ) -> AsyncIterator[StreamEvent]:
        conv_id = await self._resolve_conversation(caller.user_id, conversation_id)
        turn_id = await self._start_turn(conv_id, message)

        finished = False
        try:
            yield TurnStarted(turn_id=turn_id, conversation_id=conv_id)

            try:
                result = await self._run_turn(caller, conv_id, message, turn_id)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                halt = _halt_from_exc(exc)
                await self._finish_safely(turn_id, _failed(halt))
                finished = True
                yield StreamError(code=halt, message=_safe_message(halt))
                return

            await self._finish_safely(turn_id, _build_outcome(result))
            finished = True

            if result.status is TurnStatus.FAILED:
                halt = str(result.halt_reason or "internal_error")
                yield StreamError(code=halt, message=_safe_message(halt))
                return

            async for event in replay_text_iter(result.reply):
                yield event

            yield Final(
                reply=result.reply,
                outcome="halted" if result.status is TurnStatus.HALTED else "completed",
                turn_id=turn_id,
            )
        finally:
            if not finished:
                await self._finish_safely(turn_id, _failed("cancelled"))
            await self._delete_checkpoint(turn_id)

    # ---- private helpers (extracted from the existing handle()) ----------

    async def _resolve_conversation(self, user_id: str, conversation_id: str | None) -> str:
        if conversation_id is None:
            return await conversations.create_conversation(user_id)
        # Missing and not-owned are the same answer, so ids cannot be enumerated.
        if not await conversations.is_owned_by(conversation_id, user_id):
            raise ConversationNotFound()
        return conversation_id

    async def _start_turn(self, conversation_id: str, message: str) -> str:
        return await turns.start_turn(
            conversation_id=conversation_id,
            user_message=message,
            model=self._model,
            prompt_version=self._prompt_version,
            stale_after_seconds=self._stale_after,
        )

    async def _run_turn(
        self, caller: Caller, conv_id: str, message: str, turn_id: str
    ) -> TurnResult:
        history = await load_history(conv_id, limit=self._window)
        ctx = ToolContext(
            user_id=caller.user_id,
            ecom_customer_id=caller.ecom_customer_id,
            conversation_id=conv_id,
            now=self._now,
            ledger=CallLedger(),
        )
        return await self._runtime.run_turn(
            turn_id=turn_id,
            user_message=message,
            history=history,
            tool_ctx=ctx,
            today=self._now.date(),
        )

    async def _finish_turn(self, turn_id: str, outcome: TurnOutcome) -> None:
        written = await turns.finish_turn(turn_id, outcome)
        if not written:
            log.warning("chat.turn_no_longer_active", turn_id=turn_id)

    async def _finish_safely(self, turn_id: str, outcome: TurnOutcome) -> None:
        """Call finish_turn; swallow and log any exception. Never raise."""
        try:
            await asyncio.shield(asyncio.ensure_future(self._finish_turn(turn_id, outcome)))
        except Exception:
            log.exception("finish_turn failed", turn_id=turn_id)

    async def _delete_checkpoint(self, turn_id: str) -> None:
        """Existing best-effort checkpoint cleanup. Never raise."""
        if self._checkpoints is None:
            return
        try:
            await self._checkpoints.delete_turn(turn_id)
        except Exception:
            log.exception("chat.checkpoint_delete_failed", turn_id=turn_id)

    def _to_reply(self, result: TurnResult, turn_id: str, conv_id: str) -> ChatReply:
        return ChatReply(
            conversation_id=conv_id,
            turn_id=turn_id,
            reply=result.reply,
            status=result.status,
            halt_reason=result.halt_reason.value if result.halt_reason else None,
        )


# ---- module-level helpers (pure) ---------------------------------------


def _failed(halt_reason: str) -> TurnOutcome:
    """Construct a failed TurnOutcome."""
    from support_agent.agent.memory.models import TurnOutcome

    return TurnOutcome(
        status=TurnStatus.FAILED,
        halt_reason=halt_reason,
        messages=(),
        steps=0,
        tool_calls=0,
        prompt_tokens=0,
        completion_tokens=0,
        total_cost=0.0,
    )


def _halt_from_exc(exc: Exception) -> str:
    if isinstance(exc, LLMUnavailable):
        return "llm_error"
    if isinstance(exc, LLMConfigError):
        return "config_error"
    return "internal_error"


def _safe_message(halt: str) -> str:
    """Fixed, non-internal user-facing message per halt reason."""
    return {
        "llm_error": "The agent is temporarily unavailable. Please try again.",
        "config_error": "The agent is unavailable. Please try again later.",
        "cancelled": "The turn was cancelled.",
        "internal_error": "The agent stopped. Please try again.",
    }.get(halt, "The agent stopped. Please try again.")


def _http_error_for(halt: str, exc: Exception | None) -> Exception:
    """Map a halt reason to the AppError subclass that handle() raises."""
    return ServiceUnavailable()
