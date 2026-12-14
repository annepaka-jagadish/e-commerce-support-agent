"""The retrieve pseudo-tool: spec, name, and argument parser.

Pure: no I/O, no framework. The parser intercepts a `retrieve` tool call
before the Tool Gateway sees it.
"""

from __future__ import annotations

import json
from typing import Any

from support_agent.agent.contracts.actions import InvalidAction, InvalidReason, RetrieveAction

RETRIEVE_TOOL_NAME = "retrieve"
MAX_QUERIES = 3
QUERY_CHAR_LIMIT = 1000

RETRIEVE_TOOL_SPEC: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": RETRIEVE_TOOL_NAME,
        "description": (
            "Search the customer-support knowledge base for policy or help content. "
            "Use one focused query per distinct topic; at most 3 per call."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "queries": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": QUERY_CHAR_LIMIT,
                    },
                    "minItems": 1,
                    "maxItems": MAX_QUERIES,
                }
            },
            "required": ["queries"],
            "additionalProperties": False,
        },
    },
}


def _invalid(notice: str) -> InvalidAction:
    return InvalidAction(reason=InvalidReason.BAD_ARGUMENTS, notice=notice)


def parse_retrieve_arguments(call_id: str, raw: str) -> RetrieveAction | InvalidAction:
    if not raw.strip():
        return _invalid('Call retrieve with a JSON object like {"queries": ["your question"]}.')
    try:
        parsed = json.loads(raw)
    except (ValueError, RecursionError):
        return _invalid("The retrieve arguments were not valid JSON. Retry with a JSON object.")
    if not isinstance(parsed, dict):
        return _invalid("The retrieve arguments must be a JSON object with a 'queries' list.")

    queries = parsed.get("queries")
    if not isinstance(queries, list):
        return _invalid("'queries' must be a list of 1 to 3 focused strings.")
    if not (1 <= len(queries) <= MAX_QUERIES):
        return _invalid(f"'queries' must contain 1 to {MAX_QUERIES} items.")

    cleaned: list[str] = []
    seen: set[str] = set()
    for q in queries:
        if not isinstance(q, str):
            return _invalid("Every item in 'queries' must be a string.")
        t = q.strip()
        if not t:
            return _invalid("Query strings must not be blank.")
        if len(t) > QUERY_CHAR_LIMIT:
            return _invalid(f"Each query must be at most {QUERY_CHAR_LIMIT} characters.")
        canon = t.lower()
        if canon in seen:
            continue
        seen.add(canon)
        cleaned.append(t)

    return RetrieveAction(call_id=call_id, queries=tuple(cleaned))
