from __future__ import annotations

import pytest

from support_agent.agent.contracts.messages import HistoryTurn
from support_agent.agent.contracts.turn import TurnStatus
from support_agent.agent.memory import conversations
from support_agent.agent.memory.history import load_history
from support_agent.agent.memory.models import NewMessage, TurnOutcome
from support_agent.agent.memory.turns import finish_turn

TOOL_CALL = {
    "id": "c1",
    "type": "function",
    "function": {"name": "list_orders", "arguments": "{}"},
}


async def run_turn(start, user, reply=None, *, status=TurnStatus.COMPLETED, conv=None):
    turn_id = await start(user, conv=conv)
    messages = (NewMessage(role="assistant", content=reply),) if reply else ()
    await finish_turn(turn_id, TurnOutcome(status=status, messages=messages))
    return turn_id


async def test_an_empty_conversation_has_no_history(conversation_id):
    assert await load_history(conversation_id, limit=6) == []


async def test_history_is_oldest_first_and_limited_to_the_most_recent_turns(start, conversation_id):
    for i in range(5):
        await run_turn(start, f"u{i}", f"a{i}")

    history = await load_history(conversation_id, limit=3)
    assert history == [HistoryTurn("u2", "a2"), HistoryTurn("u3", "a3"), HistoryTurn("u4", "a4")]


async def test_a_failed_turn_without_a_reply_keeps_only_the_user_message(start, conversation_id):
    await run_turn(start, "hi", "Hello!")
    await run_turn(start, "where is it?", None, status=TurnStatus.FAILED)

    assert await load_history(conversation_id, limit=6) == [
        HistoryTurn("hi", "Hello!"),
        HistoryTurn("where is it?", None),
    ]


async def test_a_halted_turn_includes_its_fallback_reply(start, conversation_id):
    await run_turn(start, "x", "Sorry, I could not do that.", status=TurnStatus.HALTED)
    assert await load_history(conversation_id, limit=6) == [
        HistoryTurn("x", "Sorry, I could not do that.")
    ]


async def test_the_running_turn_is_not_part_of_the_history(start, conversation_id):
    await run_turn(start, "old", "reply")
    await start("current question, still running")

    assert await load_history(conversation_id, limit=6) == [HistoryTurn("old", "reply")]


async def test_tool_traffic_is_never_returned_only_the_final_reply(start, conversation_id):
    turn_id = await start("where is ORD-1?")
    await finish_turn(
        turn_id,
        TurnOutcome(
            status=TurnStatus.COMPLETED,
            messages=(
                NewMessage(role="assistant", tool_calls=[TOOL_CALL]),
                NewMessage(role="tool", content='{"secret":"data"}', tool_call_id="c1"),
                NewMessage(role="assistant", content="It has shipped."),
            ),
        ),
    )

    history = await load_history(conversation_id, limit=6)
    assert history == [HistoryTurn("where is ORD-1?", "It has shipped.")]


async def test_other_conversations_are_not_included(user_id, start, conversation_id):
    other = await conversations.create_conversation(user_id)
    await run_turn(start, "mine", "ok")
    await run_turn(start, "theirs", "no", conv=other)

    assert await load_history(conversation_id, limit=6) == [HistoryTurn("mine", "ok")]


async def test_limit_must_be_positive(conversation_id):
    with pytest.raises(ValueError):
        await load_history(conversation_id, limit=0)
