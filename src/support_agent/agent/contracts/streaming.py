"""The wire-level streaming contract for /chat/stream.

Only the final response is streamed; internal steps (tool calls, retrieval) are
not exposed. `TextDelta` events are produced by the server replaying the
buffered reply, not by live LLM token streaming.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

FinalOutcome = Literal["completed", "halted"]


@dataclass(frozen=True)
class TurnStarted:
    turn_id: str
    conversation_id: str


@dataclass(frozen=True)
class TextDelta:
    delta: str


@dataclass(frozen=True)
class Final:
    reply: str
    outcome: FinalOutcome
    turn_id: str


@dataclass(frozen=True)
class StreamError:
    code: str
    message: str


StreamEvent = TurnStarted | TextDelta | Final | StreamError


class EventSink(Protocol):
    async def emit(self, event: StreamEvent) -> None: ...
