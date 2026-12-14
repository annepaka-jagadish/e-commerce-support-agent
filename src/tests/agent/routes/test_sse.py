from __future__ import annotations

import json

import pytest

from support_agent.agent.contracts.streaming import (
    Final,
    StreamError,
    TextDelta,
    TurnStarted,
)
from support_agent.agent.routes.sse import encode_sse


def _parse(frame: str) -> tuple[str, dict]:
    """Return (event_name, parsed_data) from one SSE frame."""
    lines = frame.rstrip("\n").split("\n")
    assert len(lines) == 2, f"unexpected frame shape: {frame!r}"
    event_line, data_line = lines
    assert event_line.startswith("event: ")
    assert data_line.startswith("data: ")
    return event_line[len("event: ") :], json.loads(data_line[len("data: ") :])


def test_turn_started_frame() -> None:
    frame = encode_sse(TurnStarted(turn_id="t1", conversation_id="c1"))
    name, data = _parse(frame)
    assert name == "turn_started"
    assert data == {"turn_id": "t1", "conversation_id": "c1"}


def test_text_delta_frame() -> None:
    frame = encode_sse(TextDelta(delta="hello"))
    name, data = _parse(frame)
    assert name == "text_delta"
    assert data == {"delta": "hello"}


def test_final_frame() -> None:
    frame = encode_sse(Final(reply="done", outcome="completed", turn_id="t1"))
    name, data = _parse(frame)
    assert name == "final"
    assert data == {"reply": "done", "outcome": "completed", "turn_id": "t1"}


def test_error_frame() -> None:
    frame = encode_sse(StreamError(code="llm_error", message="try again"))
    name, data = _parse(frame)
    assert name == "error"
    assert data == {"code": "llm_error", "message": "try again"}


def test_frame_ends_with_blank_line() -> None:
    frame = encode_sse(TextDelta(delta="x"))
    assert frame.endswith("\n\n")
    assert not frame.endswith("\n\n\n")


def test_json_is_compact() -> None:
    """No spaces after `,` or `:` — smaller frames, easier to eyeball on the wire."""
    frame = encode_sse(TurnStarted(turn_id="t1", conversation_id="c1"))
    assert '","' in frame or '":' in frame
    assert '": "' not in frame  # no space after colon
    assert '", "' not in frame  # no space after comma


def test_unicode_survives() -> None:
    frame = encode_sse(TextDelta(delta="₹1,12,098.82"))
    _, data = _parse(frame)
    assert data == {"delta": "₹1,12,098.82"}


def test_unknown_event_type_rejected() -> None:
    class _Weird:
        pass

    with pytest.raises(TypeError):
        encode_sse(_Weird())  # type: ignore[arg-type]
