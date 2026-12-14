import base64
import json
from datetime import UTC, datetime

import pytest

from support_agent.agent.memory.pagination import (
    decode_conversation_cursor,
    decode_message_cursor,
    encode_conversation_cursor,
    encode_message_cursor,
)
from support_agent.core.errors import InvalidCursor


def _raw(payload: dict) -> str:
    return base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")


def test_conversation_cursor_roundtrip() -> None:
    ts = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
    cid = "11111111-1111-1111-1111-111111111111"
    assert decode_conversation_cursor(encode_conversation_cursor(ts, cid)) == (ts, cid)


def test_message_cursor_roundtrip() -> None:
    assert decode_message_cursor(encode_message_cursor(42)) == 42


@pytest.mark.parametrize("bad", ["", "!!!!", "not-base64!!", "e30"])  # "e30" is {}
def test_invalid_base64_or_json_raises(bad: str) -> None:
    with pytest.raises(InvalidCursor):
        decode_message_cursor(bad)


def test_wrong_version_rejected() -> None:
    with pytest.raises(InvalidCursor):
        decode_conversation_cursor(_raw({"v": 99, "ts": "2026-01-01T00:00:00", "id": "x"}))


def test_message_cursor_rejects_non_int() -> None:
    for bad_id in ("not-an-int", True, None, 1.5):
        with pytest.raises(InvalidCursor):
            decode_message_cursor(_raw({"v": 1, "id": bad_id}))


def test_conversation_cursor_rejects_bad_ts() -> None:
    with pytest.raises(InvalidCursor):
        decode_conversation_cursor(_raw({"v": 1, "ts": "not-a-date", "id": "x"}))
