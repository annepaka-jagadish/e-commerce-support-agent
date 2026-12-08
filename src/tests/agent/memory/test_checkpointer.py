from __future__ import annotations

import uuid
from datetime import date

from support_agent.agent.bootstrap import build_runtime
from support_agent.agent.contracts.actions import CallToolAction
from support_agent.agent.contracts.halt import HaltReason
from support_agent.agent.contracts.messages import Notice, ToolStep
from support_agent.agent.memory.checkpointer import Checkpointer
from support_agent.agent.tools.schemas import ToolCallAction
from support_agent.core.config import get_settings

OBSERVATION = {"status": "ok", "data": {"status": "shipped", "note": "OBS-MARKER-77"}}
TABLES = ("checkpoints", "checkpoint_blobs", "checkpoint_writes")


async def run(cp, fx, llm, *, message="where is ORD-1?", ctx=None):
    executor = fx.executor(responses={"get_order_status": OBSERVATION})
    stack = build_runtime(get_settings(), executor=executor, llm=llm, checkpointer=cp.saver)
    turn_id = str(uuid.uuid4())
    result = await stack.runtime.run_turn(
        turn_id=turn_id,
        user_message=message,
        history=(),
        tool_ctx=ctx if ctx is not None else object(),
        today=date(2026, 12, 7),
    )
    return turn_id, result


async def saved_states(cp, turn_id):
    """Every checkpointed state of the turn, newest first."""
    config = {"configurable": {"thread_id": turn_id}}
    return [t.checkpoint["channel_values"] async for t in cp.saver.alist(config)]


async def row_count(query, turn_id):
    total = 0
    for table in TABLES:
        (row,) = await query(f"SELECT count(*) AS n FROM {table} WHERE thread_id = %s", turn_id)
        total += row["n"]
    return total


async def occurrences(query, turn_id, marker):
    like = f"%{marker}%"
    (a,) = await query(
        "SELECT count(*) AS n FROM checkpoints WHERE thread_id = %s "
        "AND (checkpoint::text LIKE %s OR metadata::text LIKE %s)",
        turn_id,
        like,
        like,
    )
    (b,) = await query(
        "SELECT count(*) AS n FROM checkpoint_blobs "
        "WHERE thread_id = %s AND encode(blob, 'escape') LIKE %s",
        turn_id,
        like,
    )
    (c,) = await query(
        "SELECT count(*) AS n FROM checkpoint_writes "
        "WHERE thread_id = %s AND encode(blob, 'escape') LIKE %s",
        turn_id,
        like,
    )
    return a["n"] + b["n"] + c["n"]


async def test_setup_is_idempotent(cp):
    await cp.setup()
    await cp.setup()


async def test_our_state_types_survive_a_checkpoint_round_trip(cp, fx):
    llm = fx.llm(
        fx.tool("get_order_status", {"order_id": "ORD-1"}, id="call_a"),
        fx.reply("ORD-1 has shipped."),
    )
    turn_id, _ = await run(cp, fx, llm)
    states = await saved_states(cp, turn_id)

    final = states[0]
    assert final["final_reply"] == "ORD-1 has shipped."
    assert final["items"] == [
        ToolStep(
            call_id="call_a",
            tool="get_order_status",
            arguments={"order_id": "ORD-1"},
            observation=OBSERVATION,
        )
    ]
    pending = [s["pending_call"] for s in states if s.get("pending_call") is not None]
    assert pending == [
        CallToolAction(
            call_id="call_a",
            call=ToolCallAction(name="get_order_status", arguments={"order_id": "ORD-1"}),
        )
    ]


async def test_enums_and_notices_round_trip_too(cp, fx):
    empty = fx.result(content=None)
    turn_id, result = await run(cp, fx, fx.llm(empty, empty))
    assert result.halt_reason is HaltReason.TOO_MANY_INVALID

    final = (await saved_states(cp, turn_id))[0]
    # The checkpointer returns enums as plain strings; consumers normalise them.
    assert final["halt_reason"] == "too_many_invalid"
    assert HaltReason(final["halt_reason"]) is HaltReason.TOO_MANY_INVALID
    assert all(isinstance(item, Notice) for item in final["items"])


async def test_the_turn_environment_is_never_persisted(cp, fx, query):
    llm = fx.llm(fx.tool("get_order_status", {"order_id": "ORD-1"}), fx.reply("done"))
    turn_id, _ = await run(cp, fx, llm, message="hi ENV-MARKER-USER", ctx="ENV-MARKER-CTX")

    # Control: text that IS part of state is found, so the search can find stored text.
    assert await occurrences(query, turn_id, "OBS-MARKER-77") > 0
    assert await occurrences(query, turn_id, "ENV-MARKER-USER") == 0
    assert await occurrences(query, turn_id, "ENV-MARKER-CTX") == 0


async def test_delete_turn_removes_every_checkpoint_row(cp, fx, query):
    turn_id, _ = await run(cp, fx, fx.llm(fx.reply("hi")))
    assert await row_count(query, turn_id) > 0

    await cp.delete_turn(turn_id)
    assert await row_count(query, turn_id) == 0

    await cp.delete_turn(turn_id)  # deleting twice is fine
    await cp.delete_turn(str(uuid.uuid4()))  # an unknown thread is fine


class BrokenSaver:
    async def adelete_thread(self, thread_id):
        raise RuntimeError("database is gone")


async def test_a_failed_delete_never_raises():
    await Checkpointer(BrokenSaver()).delete_turn("some-turn")
