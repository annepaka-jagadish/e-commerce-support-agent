from __future__ import annotations

import pytest

from support_agent.agent.contracts.halt import HaltReason
from support_agent.agent.contracts.llm import LLMUnavailable
from support_agent.agent.contracts.result import TurnResult
from support_agent.agent.contracts.streaming import (
    Final,
    StreamError,
    TextDelta,
    TurnStarted,
)
from support_agent.agent.contracts.turn import TurnStatus
from support_agent.core.errors import ConversationNotFound


def _completed(reply: str) -> TurnResult:
    return TurnResult(
        status=TurnStatus.COMPLETED,
        reply=reply,
        halt_reason=None,
        tool_steps=(),
        steps=0,
        tool_calls=0,
        prompt_tokens=0,
        completion_tokens=0,
        total_cost=0.0,
    )


@pytest.fixture
async def service(make_service, fx):
    return make_service(fx.llm())


async def test_stream_happy_path(service, caller, monkeypatch) -> None:
    async def fake_run(caller, conv_id, message, turn_id):
        return _completed("Hello! How can I help?")

    monkeypatch.setattr(service, "_run_turn", fake_run)
    events = [e async for e in service.handle_stream(caller, "hi")]

    assert isinstance(events[0], TurnStarted)
    assert all(isinstance(e, TextDelta) for e in events[1:-1])
    assert isinstance(events[-1], Final)
    assert events[-1].outcome == "completed"
    assert "".join(e.delta for e in events[1:-1]) == "Hello! How can I help?"


async def test_stream_halted_yields_final_with_halted_outcome(service, caller, monkeypatch) -> None:
    async def fake_run(caller, conv_id, message, turn_id):
        return TurnResult(
            status=TurnStatus.HALTED,
            reply="I could not complete that.",
            halt_reason=HaltReason.MAX_STEPS,
            tool_steps=(),
            steps=6,
            tool_calls=2,
            prompt_tokens=100,
            completion_tokens=20,
            total_cost=0.001,
        )

    monkeypatch.setattr(service, "_run_turn", fake_run)
    events = [e async for e in service.handle_stream(caller, "hi")]
    assert isinstance(events[-1], Final)
    assert events[-1].outcome == "halted"


async def test_stream_llm_error_yields_stream_error_and_finishes_turn(
    service, caller, monkeypatch
) -> None:
    async def fake_run(caller, conv_id, message, turn_id):
        raise LLMUnavailable("boom")

    monkeypatch.setattr(service, "_run_turn", fake_run)
    events = [e async for e in service.handle_stream(caller, "hi")]
    assert isinstance(events[0], TurnStarted)
    assert isinstance(events[-1], StreamError)
    assert events[-1].code == "llm_error"


async def test_stream_unknown_conversation_raises_before_any_event(service, caller) -> None:
    agen = service.handle_stream(
        caller,
        "hi",
        conversation_id="00000000-0000-0000-0000-000000000000",
    )
    with pytest.raises(ConversationNotFound):
        await agen.__anext__()


async def test_stream_finishes_turn_in_db(service, caller, monkeypatch, query) -> None:
    async def fake_run(caller, conv_id, message, turn_id):
        return _completed("ok")

    monkeypatch.setattr(service, "_run_turn", fake_run)
    events = [e async for e in service.handle_stream(caller, "hi")]
    turn_id = events[0].turn_id
    rows = await query("SELECT status, halt_reason FROM agent_turns WHERE id = %s::uuid", turn_id)
    assert rows[0]["status"] == "completed"
    assert rows[0]["halt_reason"] is None


async def test_stream_aclose_during_replay_keeps_turn_completed(
    service, caller, monkeypatch, query
) -> None:
    """Client disconnecting after the turn finished must not change the DB row."""

    async def fake_run(caller, conv_id, message, turn_id):
        return _completed("A" * 500)

    monkeypatch.setattr(service, "_run_turn", fake_run)
    agen = service.handle_stream(caller, "hi")
    first = await agen.__anext__()
    assert isinstance(first, TurnStarted)
    second = await agen.__anext__()
    assert isinstance(second, TextDelta)  # turn is now completed in DB
    await agen.aclose()

    rows = await query("SELECT status FROM agent_turns WHERE id = %s::uuid", first.turn_id)
    assert rows[0]["status"] == "completed"


async def test_stream_aclose_before_run_marks_turn_cancelled(
    service, caller, monkeypatch, query
) -> None:
    """Client disconnecting before the turn ran ends it as failed/cancelled."""

    async def fake_run(caller, conv_id, message, turn_id):
        return _completed("never seen")

    monkeypatch.setattr(service, "_run_turn", fake_run)
    agen = service.handle_stream(caller, "hi")
    first = await agen.__anext__()
    assert isinstance(first, TurnStarted)
    await agen.aclose()

    rows = await query(
        "SELECT status, halt_reason FROM agent_turns WHERE id = %s::uuid", first.turn_id
    )
    assert rows[0]["status"] == "failed"
    assert rows[0]["halt_reason"] == "cancelled"
