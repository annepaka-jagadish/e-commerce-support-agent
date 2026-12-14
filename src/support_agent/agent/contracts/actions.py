"""The one thing the model can decide per step.

Plain data. `CallToolAction` wraps the tools package's `ToolCallAction` (which carries no
identity) with the provider's call id, which the message protocol needs to pair a call with its
result. Retrieve and Escalate actions are added by later slices.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from support_agent.agent.tools.schemas import ToolCallAction


class InvalidReason(StrEnum):
    TRUNCATED = "truncated"
    CONTENT_FILTERED = "content_filtered"
    MULTIPLE_TOOL_CALLS = "multiple_tool_calls"
    MALFORMED_TOOL_CALL = "malformed_tool_call"
    UNKNOWN_TOOL = "unknown_tool"
    BAD_ARGUMENTS = "bad_arguments"
    EMPTY_OUTPUT = "empty_output"


@dataclass(frozen=True, slots=True)
class CallToolAction:
    call_id: str
    call: ToolCallAction


@dataclass(frozen=True, slots=True)
class RespondAction:
    text: str


@dataclass(frozen=True, slots=True)
class InvalidAction:
    reason: InvalidReason
    notice: str  # LLM-facing correction; the context builder adds the "internal notice" prefix


@dataclass(frozen=True, slots=True)
class RetrieveAction:
    call_id: str
    queries: tuple[str, ...]


Action = CallToolAction | RetrieveAction | RespondAction | InvalidAction
