from __future__ import annotations

import json

from support_agent.agent.contracts.streaming import (
    Final,
    StreamError,
    TextDelta,
    TurnStarted,
)
from support_agent.core.errors import ConversationBusy, ConversationNotFound


def _parse_sse(body: str) -> list[tuple[str, dict]]:
    """Parse an SSE body into [(event_name, data), ...]. Ignores keepalives."""
    frames = [f for f in body.split("\n\n") if f.strip()]
    out: list[tuple[str, dict]] = []
    for frame in frames:
        event = data = None
        for line in frame.split("\n"):
            if line.startswith("event: "):
                event = line[len("event: ") :]
            elif line.startswith("data: "):
                data = json.loads(line[len("data: ") :])
        if event is not None:
            out.append((event, data))
    return out


async def test_chat_stream_returns_sse_frames(conv_client, as_user, stub_chat_service) -> None:
    as_user("00000000-0000-0000-0000-000000000001")
    stub_chat_service(
        [
            TurnStarted(turn_id="t1", conversation_id="c1"),
            TextDelta(delta="Hello "),
            TextDelta(delta="world"),
            Final(reply="Hello world", outcome="completed", turn_id="t1"),
        ]
    )
    r = await conv_client.post("/chat/stream", json={"message": "hi"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.headers["cache-control"] == "no-cache"
    assert r.headers["x-accel-buffering"] == "no"

    events = _parse_sse(r.text)
    assert [name for name, _ in events] == [
        "turn_started",
        "text_delta",
        "text_delta",
        "final",
    ]
    assert events[0][1] == {"turn_id": "t1", "conversation_id": "c1"}
    assert events[1][1] == {"delta": "Hello "}
    assert events[3][1] == {
        "reply": "Hello world",
        "outcome": "completed",
        "turn_id": "t1",
    }


async def test_chat_stream_404_for_missing_conversation(
    conv_client, as_user, stub_chat_service
) -> None:
    as_user("00000000-0000-0000-0000-000000000001")
    stub_chat_service([], exc=ConversationNotFound())
    r = await conv_client.post("/chat/stream", json={"message": "hi"})
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "CONVERSATION_NOT_FOUND"


async def test_chat_stream_409_for_busy_conversation(
    conv_client, as_user, stub_chat_service
) -> None:
    as_user("00000000-0000-0000-0000-000000000001")
    stub_chat_service([], exc=ConversationBusy())
    r = await conv_client.post("/chat/stream", json={"message": "hi"})
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "CONVERSATION_BUSY"


async def test_chat_stream_emits_stream_error_frame_when_service_yields_one(
    conv_client, as_user, stub_chat_service
) -> None:
    as_user("00000000-0000-0000-0000-000000000001")
    stub_chat_service(
        [
            TurnStarted(turn_id="t1", conversation_id="c1"),
            StreamError(code="llm_error", message="The agent is temporarily unavailable."),
        ]
    )
    r = await conv_client.post("/chat/stream", json={"message": "hi"})
    assert r.status_code == 200
    events = _parse_sse(r.text)
    assert [name for name, _ in events] == ["turn_started", "error"]
    assert events[-1][1]["code"] == "llm_error"


async def test_chat_stream_422_on_bad_body(conv_client, as_user, stub_chat_service) -> None:
    as_user("00000000-0000-0000-0000-000000000001")
    stub_chat_service([])
    r = await conv_client.post("/chat/stream", json={"wrong": "field"})
    assert r.status_code == 422


async def test_chat_stream_requires_auth(conv_client, stub_chat_service) -> None:
    stub_chat_service([])
    # No as_user() override → get_caller falls through to real auth → 401.
    r = await conv_client.post("/chat/stream", json={"message": "hi"})
    assert r.status_code == 401


async def test_chat_stream_rejects_blank_message(conv_client, as_user, stub_chat_service) -> None:
    as_user("00000000-0000-0000-0000-000000000001")
    stub_chat_service([])
    r = await conv_client.post("/chat/stream", json={"message": "   "})
    assert r.status_code == 422
