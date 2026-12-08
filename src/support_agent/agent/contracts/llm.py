"""Contracts for talking to a language model.

Plain data plus one protocol. Nothing here knows about a provider SDK, prompts, tools or the
graph, so any piece can be faked or replaced on its own.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

# OpenAI chat-format message and tool definition, as plain dicts.
Message = dict[str, Any]
ToolDefinition = dict[str, Any]


class LLMError(Exception):
    """Base class for model-access failures."""


class LLMConfigError(LLMError):
    """Misconfiguration, or a request the provider rejected. Retrying will not help."""


class LLMUnavailable(LLMError):
    """A transient failure that outlived the retries or the deadline."""


@dataclass(frozen=True, slots=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost: float = 0.0  # as reported by the provider; currency not yet confirmed

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.prompt_tokens + other.prompt_tokens,
            self.completion_tokens + other.completion_tokens,
            self.cost + other.cost,
        )


@dataclass(frozen=True, slots=True)
class LLMToolCall:
    id: str
    name: str
    arguments: str  # raw JSON text; parsing and validation happen in the action parser


@dataclass(frozen=True, slots=True)
class LLMResult:
    content: str | None
    tool_calls: tuple[LLMToolCall, ...]
    finish_reason: str | None
    usage: Usage
    model: str
    latency_seconds: float


class LLMClient(Protocol):
    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolDefinition] | None = None,
        *,
        deadline: float | None = None,
    ) -> LLMResult:
        """One model call. `deadline` is a `time.monotonic()` value; retries never pass it."""
        ...
