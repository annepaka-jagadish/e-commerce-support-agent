"""Turn lifecycle: start (user message saved at once) and finish (everything else, atomically).

Two units of work per turn, each its own transaction:
  start_turn   sweeps stale turns, inserts the running turn and the user message, commits.
  finish_turn  writes the turn's assistant/tool messages and final totals together, or nothing.
A crash between them leaves a `running` turn with only the user message, which the next
request's stale sweep turns into `failed`.
"""

from __future__ import annotations

from typing import Any, cast

from psycopg.errors import UniqueViolation
from psycopg.types.json import Jsonb

from support_agent.agent.contracts.turn import TurnStatus
from support_agent.agent.memory.models import TurnOutcome
from support_agent.core.db import agent_connection
from support_agent.core.errors import ConversationBusy

_ONE_ACTIVE_INDEX = "uq_agent_turns_one_active"
_TERMINAL = frozenset({TurnStatus.COMPLETED, TurnStatus.HALTED, TurnStatus.FAILED})

_SWEEP_STALE = """
    UPDATE agent_turns
    SET status = 'failed', halt_reason = 'stale', ended_at = now()
    WHERE conversation_id = %(conversation_id)s
      AND status = 'running'
      AND started_at < now() - make_interval(secs => %(stale_after)s)
"""

_INSERT_TURN = """
    INSERT INTO agent_turns (conversation_id, model, prompt_version)
    VALUES (%(conversation_id)s, %(model)s, %(prompt_version)s)
    RETURNING id::text AS id
"""

_INSERT_USER_MESSAGE = """
    INSERT INTO messages (conversation_id, turn_id, role, content)
    VALUES (%(conversation_id)s, %(turn_id)s, 'user', %(content)s)
"""

_FINISH_TURN = """
    UPDATE agent_turns
    SET status = %(status)s,
        halt_reason = %(halt_reason)s,
        ended_at = now(),
        steps = %(steps)s,
        tool_calls = %(tool_calls)s,
        prompt_tokens = %(prompt_tokens)s,
        completion_tokens = %(completion_tokens)s,
        total_cost = %(total_cost)s
    WHERE id = %(turn_id)s AND status IN ('running', 'awaiting_approval')
    RETURNING conversation_id::text AS conversation_id
"""

_INSERT_MESSAGE = """
    INSERT INTO messages
        (conversation_id, turn_id, role, content, tool_calls, tool_call_id, tool_name)
    VALUES (%s, %s, %s, %s, %s, %s, %s)
"""


async def start_turn(
    *,
    conversation_id: str,
    user_message: str,
    model: str,
    prompt_version: str,
    stale_after_seconds: float,
) -> str:
    """Begin a turn. Raises ConversationBusy if the conversation already has an active one."""
    try:
        async with agent_connection() as conn, conn.transaction():
            await conn.execute(
                _SWEEP_STALE,
                {"conversation_id": conversation_id, "stale_after": stale_after_seconds},
            )
            cur = await conn.execute(
                _INSERT_TURN,
                {
                    "conversation_id": conversation_id,
                    "model": model,
                    "prompt_version": prompt_version,
                },
            )
            turn_id = str(cast("dict[str, Any]", await cur.fetchone())["id"])
            await conn.execute(
                _INSERT_USER_MESSAGE,
                {
                    "conversation_id": conversation_id,
                    "turn_id": turn_id,
                    "content": user_message,
                },
            )
            await conn.execute(
                "UPDATE conversations SET last_active_at = now() WHERE id = %(cid)s::uuid",
                {"cid": conversation_id},
            )
    except UniqueViolation as exc:
        if exc.diag.constraint_name == _ONE_ACTIVE_INDEX:
            raise ConversationBusy() from exc
        raise
    return turn_id


async def finish_turn(turn_id: str, outcome: TurnOutcome) -> bool:
    """Write the turn's messages and totals atomically.

    Returns False, writing nothing, if the turn is no longer active (for example the stale
    sweep already failed it). All-or-nothing: if any message insert fails the turn stays running.
    """
    if outcome.status not in _TERMINAL:
        raise ValueError(f"finish_turn needs a terminal status, got {outcome.status!r}")

    async with agent_connection() as conn, conn.transaction():
        cur = await conn.execute(
            _FINISH_TURN,
            {
                "turn_id": turn_id,
                "status": outcome.status.value,
                "halt_reason": outcome.halt_reason,
                "steps": outcome.steps,
                "tool_calls": outcome.tool_calls,
                "prompt_tokens": outcome.prompt_tokens,
                "completion_tokens": outcome.completion_tokens,
                "total_cost": outcome.total_cost,
            },
        )
        row = cast("dict[str, Any] | None", await cur.fetchone())
        if row is None:
            return False
        conversation_id = str(row["conversation_id"])

        if outcome.messages:
            async with conn.cursor() as cursor:
                await cursor.executemany(
                    _INSERT_MESSAGE,
                    [
                        (
                            conversation_id,
                            turn_id,
                            m.role,
                            m.content,
                            Jsonb(m.tool_calls) if m.tool_calls is not None else None,
                            m.tool_call_id,
                            m.tool_name,
                        )
                        for m in outcome.messages
                    ],
                )
        await conn.execute(
            "UPDATE conversations SET last_active_at = now() WHERE id = %s",
            (conversation_id,),
        )
    return True


async def get_active_turn(conversation_id: str) -> dict[str, Any] | None:
    async with agent_connection() as conn:
        cur = await conn.execute(
            """
            SELECT id::text     AS id,
                   status       AS status,
                   started_at   AS started_at
            FROM agent_turns
            WHERE conversation_id = %(cid)s::uuid
              AND status IN ('running','awaiting_approval')
            LIMIT 1
            """,
            {"cid": conversation_id},
        )
        row = await cur.fetchone()
    return cast("dict[str, Any] | None", row)


async def get_latest_turn(conversation_id: str) -> dict[str, Any] | None:
    """Most recent terminal turn (completed / halted / failed). Used for 'last outcome'."""
    async with agent_connection() as conn:
        cur = await conn.execute(
            """
            SELECT id::text         AS id,
                   status           AS status,
                   halt_reason      AS halt_reason,
                   started_at       AS started_at,
                   ended_at         AS ended_at,
                   steps            AS steps,
                   tool_calls       AS tool_calls
            FROM agent_turns
            WHERE conversation_id = %(cid)s::uuid
              AND status NOT IN ('running','awaiting_approval')
            ORDER BY seq DESC
            LIMIT 1
            """,
            {"cid": conversation_id},
        )
        row = await cur.fetchone()
    return cast("dict[str, Any] | None", row)
