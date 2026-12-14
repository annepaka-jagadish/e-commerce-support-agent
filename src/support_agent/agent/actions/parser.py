"""Turns one model result into exactly one action.

Pure: no I/O, no clock, no logging. The one-action rule is enforced here, in code, not trusted to
the model. Anything that is not a clean single tool call or a clean text reply becomes an
`InvalidAction` carrying a short correction for the model, never an exception.

The parser does not police tool arguments. If the model puts an identity field in them, the
gateway rejects the call; keeping that decision in one place is deliberate.
"""

from __future__ import annotations

import json
from collections.abc import Collection
from typing import Any

from pydantic import ValidationError

from support_agent.agent.contracts.actions import (
    Action,
    CallToolAction,
    InvalidAction,
    InvalidReason,
    RespondAction,
    ToolCallAction,
)
from support_agent.agent.contracts.llm import LLMResult, LLMToolCall
from support_agent.agent.retrieval.action import parse_retrieve_arguments

_NOTICES: dict[InvalidReason, str] = {
    InvalidReason.TRUNCATED: (
        "Your last message was cut off because it was too long. Answer again, more briefly."
    ),
    InvalidReason.CONTENT_FILTERED: (
        "Your last message was blocked by a content filter. Answer again with a short, plain reply."
    ),
    InvalidReason.MULTIPLE_TOOL_CALLS: (
        "You called more than one tool in a single step. Call exactly one tool at a time."
    ),
    InvalidReason.MALFORMED_TOOL_CALL: "The tool call was malformed. Call exactly one tool again.",
    InvalidReason.UNKNOWN_TOOL: "That tool does not exist. Available tools: {tools}.",
    InvalidReason.BAD_ARGUMENTS: (
        "The tool arguments were not a valid JSON object. Call the tool again with valid "
        "JSON arguments."
    ),
    InvalidReason.EMPTY_OUTPUT: (
        "You produced no reply and no tool call. Either call a tool or write a reply to "
        "the customer."
    ),
}


def _invalid(reason: InvalidReason, **fmt: str) -> InvalidAction:
    return InvalidAction(reason=reason, notice=_NOTICES[reason].format(**fmt))


def parse_action(
    result: LLMResult,
    known_tools: Collection[str],
    *,
    retrieval_tool_name: str | None = None,
) -> Action:
    if result.finish_reason == "length":
        return _invalid(InvalidReason.TRUNCATED)
    if result.finish_reason == "content_filter":
        return _invalid(InvalidReason.CONTENT_FILTERED)

    if len(result.tool_calls) > 1:
        return _invalid(InvalidReason.MULTIPLE_TOOL_CALLS)
    if result.tool_calls:
        return _parse_tool_call(result.tool_calls[0], known_tools, retrieval_tool_name)

    text = (result.content or "").strip()
    if not text:
        return _invalid(InvalidReason.EMPTY_OUTPUT)
    return RespondAction(text=text)


def _parse_tool_call(
    call: LLMToolCall,
    known_tools: Collection[str],
    retrieval_tool_name: str | None,
) -> Action:
    if not call.id or not call.name:
        return _invalid(InvalidReason.MALFORMED_TOOL_CALL)
    if retrieval_tool_name is not None and call.name == retrieval_tool_name:
        return parse_retrieve_arguments(call.id, call.arguments or "")
    if call.name not in known_tools:
        return _invalid(InvalidReason.UNKNOWN_TOOL, tools=", ".join(sorted(known_tools)))

    raw = (call.arguments or "").strip()
    arguments: dict[str, Any] = {}
    if raw:  # some models send "" for a tool with no arguments
        try:
            parsed = json.loads(raw)
        except (ValueError, RecursionError):
            return _invalid(InvalidReason.BAD_ARGUMENTS)
        if not isinstance(parsed, dict):
            return _invalid(InvalidReason.BAD_ARGUMENTS)
        arguments = parsed

    try:
        action = ToolCallAction(name=call.name, arguments=arguments)
    except ValidationError:
        return _invalid(InvalidReason.MALFORMED_TOOL_CALL)
    return CallToolAction(call_id=call.id, call=action)
