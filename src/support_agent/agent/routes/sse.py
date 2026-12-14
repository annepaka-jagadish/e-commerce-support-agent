"""Minimal SSE frame encoder. Pure; no I/O."""

from __future__ import annotations

import json
from typing import Any

from support_agent.agent.contracts.streaming import (
    Final,
    StreamError,
    StreamEvent,
    TextDelta,
    TurnStarted,
)


def encode_sse(event: StreamEvent) -> str:
    """Return one SSE frame: `event:` line, `data:` line, blank line."""
    name, payload = _serialize(event)
    body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    return f"event: {name}\ndata: {body}\n\n"


def _serialize(event: StreamEvent) -> tuple[str, dict[str, Any]]:
    if isinstance(event, TurnStarted):
        return "turn_started", {
            "turn_id": event.turn_id,
            "conversation_id": event.conversation_id,
        }
    if isinstance(event, TextDelta):
        return "text_delta", {"delta": event.delta}
    if isinstance(event, Final):
        return "final", {
            "reply": event.reply,
            "outcome": event.outcome,
            "turn_id": event.turn_id,
        }
    if isinstance(event, StreamError):
        return "error", {"code": event.code, "message": event.message}
    raise TypeError(f"unknown event type: {type(event).__name__}")
