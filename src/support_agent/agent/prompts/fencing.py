"""Makes tool output safe to show the model as data.

Tool results can contain free text written by customers or carriers (delivery notes, event
descriptions, reasons), which may carry injected instructions. This module cannot make a model
immune to that; it makes injection harder and guarantees the structure:

- invisible and control characters are removed (they hide instructions);
- every string is length-capped;
- after JSON serialisation every "<" and ">" is escaped, so data can never contain a tag and
  cannot close or forge the fence.

The real defences are structural (gateway scoping, read-only tools, later the output guard).
"""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any

MAX_STRING_CHARS = 300
TRUNCATION_MARKER = "…[truncated]"

_ATTRIBUTE_UNSAFE = re.compile(r"[^a-z0-9_]")


def clean_text(value: str, max_chars: int = MAX_STRING_CHARS) -> str:
    kept: list[str] = []
    for ch in value:
        if ch in "\n\r\t":
            kept.append(" ")
        elif unicodedata.category(ch) not in {"Cc", "Cf"}:
            kept.append(ch)
    text = "".join(kept)
    if len(text) > max_chars:
        text = text[:max_chars] + TRUNCATION_MARKER
    return text


def sanitize(value: Any, max_chars: int = MAX_STRING_CHARS) -> Any:
    if isinstance(value, str):
        return clean_text(value, max_chars)
    if isinstance(value, dict):
        return {clean_text(str(k), max_chars): sanitize(v, max_chars) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [sanitize(v, max_chars) for v in value]
    return value


def _attribute(value: object, default: str) -> str:
    cleaned = _ATTRIBUTE_UNSAFE.sub("", str(value).lower())
    return cleaned or default


def fence_tool_result(
    tool: str, observation: dict[str, Any], max_chars: int = MAX_STRING_CHARS
) -> str:
    status = _attribute(observation.get("status", ""), "unknown")
    body = json.dumps(
        sanitize(observation, max_chars),
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )
    body = body.replace("<", "\\u003c").replace(">", "\\u003e")
    tool_name = _attribute(tool, "unknown")
    return f'<tool_result tool="{tool_name}" status="{status}">\n{body}\n</tool_result>'
