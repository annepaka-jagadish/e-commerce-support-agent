from __future__ import annotations

import psycopg
import pytest

from support_agent.agent.contracts.turn import TurnStatus
from support_agent.agent.memory import conversations
from support_agent.agent.memory.models import NewMessage, TurnOutcome
from support_agent.agent.memory.turns import finish_turn
from support_agent.core.errors import ConversationBusy

TOOL_CALL = {
    "id": "call_1",
    "type": "function",
    "function": {"name": "get_order_status", "arguments": '{"order_id":"ORD-1"}'},
}


async def test_start_turn_stores_a_running_turn_and_the_user_message(start, query):
    turn_id = await start("where is my order?")

    (turn,) = await query(
        "SELECT id::text AS id, status, model, prompt_version, ended_at FROM agent_turns"
    )
    assert turn["id"] == turn_id
    assert turn["status"] == "running"
    assert (turn["model"], turn["prompt_version"]) == ("test-model", "1")
    assert turn["ended_at"] is None

    messages = await query("SELECT role, content, turn_id::text AS turn_id FROM messages")
    assert messages == [{"role": "user", "content": "where is my order?", "turn_id": turn_id}]


async def test_a_second_active_turn_is_rejected_and_leaves_no_trace(start, query):
    await start("first")
    with pytest.raises(ConversationBusy):
        await start("second")

    assert [r["content"] for r in await query("SELECT content FROM messages")] == ["first"]
    assert len(await query("SELECT 1 FROM agent_turns")) == 1


async def test_different_conversations_can_run_turns_at_the_same_time(user_id, start):
    other = await conversations.create_conversation(user_id)
    await start("one")
    await start("two", conv=other)


async def test_a_new_turn_is_allowed_once_the_previous_one_finished(start):
    first = await start("one")
    await finish_turn(first, TurnOutcome(status=TurnStatus.COMPLETED))
    await start("two")


async def test_a_stale_running_turn_is_failed_and_replaced(start, execute, query):
    old = await start("old")
    await execute("UPDATE agent_turns SET started_at = now() - interval '1 hour'")

    new = await start("new", stale=60.0)

    rows = {
        r["id"]: r
        for r in await query(
            "SELECT id::text AS id, status, halt_reason, ended_at FROM agent_turns"
        )
    }
    assert rows[old]["status"] == "failed"
    assert rows[old]["halt_reason"] == "stale"
    assert rows[old]["ended_at"] is not None
    assert rows[new]["status"] == "running"


async def test_a_recent_running_turn_is_not_swept(start):
    await start("active")
    with pytest.raises(ConversationBusy):
        await start("too soon", stale=300.0)


async def test_finish_writes_messages_and_totals_together(start, conversation_id, query):
    turn_id = await start("where is ORD-1?")
    (before,) = await query("SELECT last_active_at FROM conversations")

    messages = (
        NewMessage(role="assistant", tool_calls=[TOOL_CALL]),
        NewMessage(
            role="tool",
            content='{"status":"ok"}',
            tool_call_id="call_1",
            tool_name="get_order_status",
        ),
        NewMessage(role="assistant", content="It has shipped."),
    )
    ok = await finish_turn(
        turn_id,
        TurnOutcome(
            status=TurnStatus.COMPLETED,
            steps=2,
            tool_calls=1,
            prompt_tokens=200,
            completion_tokens=40,
            total_cost=3.5e-05,
            messages=messages,
        ),
    )
    assert ok

    (turn,) = await query(
        "SELECT status, halt_reason, steps, tool_calls, prompt_tokens, completion_tokens, "
        "total_cost, ended_at FROM agent_turns"
    )
    assert turn["status"] == "completed"
    assert turn["halt_reason"] is None
    assert (turn["steps"], turn["tool_calls"]) == (2, 1)
    assert (turn["prompt_tokens"], turn["completion_tokens"]) == (200, 40)
    assert float(turn["total_cost"]) == pytest.approx(3.5e-05)
    assert turn["ended_at"] is not None

    rows = await query(
        "SELECT role, content, tool_calls, tool_call_id, tool_name FROM messages ORDER BY id"
    )
    assert [r["role"] for r in rows] == ["user", "assistant", "tool", "assistant"]
    assert rows[1]["content"] is None
    assert rows[1]["tool_calls"][0]["id"] == "call_1"
    assert (rows[2]["tool_call_id"], rows[2]["tool_name"]) == ("call_1", "get_order_status")
    assert rows[3]["content"] == "It has shipped."

    (after,) = await query("SELECT last_active_at FROM conversations")
    assert after["last_active_at"] > before["last_active_at"]


async def test_a_halted_turn_records_its_reason(start, query):
    turn_id = await start("x")
    await finish_turn(
        turn_id,
        TurnOutcome(
            status=TurnStatus.HALTED,
            halt_reason="max_steps",
            messages=(NewMessage(role="assistant", content="Sorry, I could not do that."),),
        ),
    )
    (turn,) = await query("SELECT status, halt_reason FROM agent_turns")
    assert (turn["status"], turn["halt_reason"]) == ("halted", "max_steps")


async def test_a_failing_message_write_rolls_back_the_whole_finish(start, query):
    turn_id = await start("x")
    bad = TurnOutcome(
        status=TurnStatus.COMPLETED,
        messages=(
            NewMessage(role="assistant", content="fine"),
            NewMessage(role="bogus", content="rejected by the CHECK constraint"),  # type: ignore[arg-type]
        ),
    )
    with pytest.raises(psycopg.errors.CheckViolation):
        await finish_turn(turn_id, bad)

    (turn,) = await query("SELECT status, ended_at FROM agent_turns")
    assert turn["status"] == "running"
    assert turn["ended_at"] is None
    assert [r["role"] for r in await query("SELECT role FROM messages")] == ["user"]


async def test_finishing_a_turn_that_is_no_longer_active_writes_nothing(start, execute, query):
    turn_id = await start("x")
    await execute("UPDATE agent_turns SET status = 'failed', halt_reason = 'stale'")

    ok = await finish_turn(
        turn_id,
        TurnOutcome(
            status=TurnStatus.COMPLETED,
            messages=(NewMessage(role="assistant", content="too late"),),
        ),
    )
    assert ok is False
    assert [r["role"] for r in await query("SELECT role FROM messages")] == ["user"]


@pytest.mark.parametrize("status", [TurnStatus.RUNNING, TurnStatus.AWAITING_APPROVAL])
async def test_finish_rejects_non_terminal_statuses(start, status):
    turn_id = await start("x")
    with pytest.raises(ValueError):
        await finish_turn(turn_id, TurnOutcome(status=status))
