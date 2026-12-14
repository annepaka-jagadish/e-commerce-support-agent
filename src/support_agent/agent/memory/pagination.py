"""Opaque pagination cursors. Pure encode/decode; no DB access."""

from __future__ import annotations

import base64
import json
from datetime import datetime
from typing import Any

from support_agent.core.errors import InvalidCursor

_CURSOR_VERSION = 1


def _encode(payload: dict[str, Any]) -> str:
    raw = json.dumps({"v": _CURSOR_VERSION, **payload}, separators=(",", ":"), sort_keys=True)
    return base64.urlsafe_b64encode(raw.encode("utf-8")).decode("ascii").rstrip("=")


def _decode(cursor: str) -> dict[str, Any]:
    try:
        padding = "=" * (-len(cursor) % 4)
        data = json.loads(base64.urlsafe_b64decode(cursor + padding))
    except (ValueError, json.JSONDecodeError) as exc:
        raise InvalidCursor() from exc
    if not isinstance(data, dict) or data.get("v") != _CURSOR_VERSION:
        raise InvalidCursor()
    return {k: v for k, v in data.items() if k != "v"}


def encode_conversation_cursor(last_active_at: datetime, conversation_id: str) -> str:
    return _encode({"ts": last_active_at.isoformat(), "id": conversation_id})


def decode_conversation_cursor(cursor: str) -> tuple[datetime, str]:
    data = _decode(cursor)
    ts, cid = data.get("ts"), data.get("id")
    if not isinstance(ts, str) or not isinstance(cid, str):
        raise InvalidCursor()
    try:
        parsed_ts = datetime.fromisoformat(ts)
    except ValueError as exc:
        raise InvalidCursor() from exc
    return parsed_ts, cid


def encode_message_cursor(message_id: int) -> str:
    return _encode({"id": message_id})


def decode_message_cursor(cursor: str) -> int:
    data = _decode(cursor)
    mid = data.get("id")
    if not isinstance(mid, int) or isinstance(mid, bool):
        raise InvalidCursor()
    return mid
