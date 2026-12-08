"""Plain data for what a turn knows: earlier turns and the current turn's in-flight steps.

The context builder turns these into provider messages. Earlier turns are replayed as plain user
and assistant text only; tool calls and tool results are replayed only within the current turn.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class HistoryTurn:
    """One earlier turn. `assistant` is None when the turn never produced a reply (failed)."""

    user: str
    assistant: str | None = None


@dataclass(frozen=True, slots=True)
class ToolStep:
    """A completed tool call in the current turn, with its observation (JSON-safe dict)."""

    call_id: str
    tool: str
    arguments: dict[str, Any]
    observation: dict[str, Any]


@dataclass(frozen=True, slots=True)
class Notice:
    """A correction shown to the model after an invalid action. Never stored in history."""

    text: str


TurnItem = ToolStep | Notice
