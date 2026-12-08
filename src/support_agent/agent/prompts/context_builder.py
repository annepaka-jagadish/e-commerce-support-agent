"""Assembles the messages for one model call. Pure: no I/O, no clock.

Order is fixed so the provider can cache the prefix: system prompt, then earlier turns, then the
current turn. Earlier turns appear as plain user and assistant text; a turn with no reply (it
failed) contributes only its user message, which is valid for the API. Tool calls and results
appear only for the current turn, always as a matched pair, with results fenced.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

from support_agent.agent.contracts.llm import Message
from support_agent.agent.contracts.messages import HistoryTurn, Notice, ToolStep, TurnItem
from support_agent.agent.prompts.fencing import fence_tool_result

INTERNAL_NOTICE_PREFIX = "[internal notice, not from the customer] "


def build_messages(
    *,
    system: str,
    history: Sequence[HistoryTurn],
    user_message: str,
    items: Sequence[TurnItem] = (),
    window_turns: int,
) -> list[Message]:
    if window_turns < 1:
        raise ValueError("window_turns must be at least 1")

    messages: list[Message] = [{"role": "system", "content": system}]
    for turn in history[-window_turns:]:
        messages.append({"role": "user", "content": turn.user})
        if turn.assistant:
            messages.append({"role": "assistant", "content": turn.assistant})

    messages.append({"role": "user", "content": user_message})
    for item in items:
        if isinstance(item, ToolStep):
            messages.extend(_tool_step(item))
        elif isinstance(item, Notice):
            messages.append({"role": "user", "content": INTERNAL_NOTICE_PREFIX + item.text})
    return messages


def _tool_step(step: ToolStep) -> list[Message]:
    arguments = json.dumps(step.arguments, ensure_ascii=False, separators=(",", ":"), default=str)
    return [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": step.call_id,
                    "type": "function",
                    "function": {"name": step.tool, "arguments": arguments},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": step.call_id,
            "content": fence_tool_result(step.tool, step.observation),
        },
    ]
