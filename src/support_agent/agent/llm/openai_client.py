"""OpenAI-SDK implementation of `LLMClient`, pointed at any OpenAI-compatible router.

Owns timeouts, bounded retries and cost extraction. Knows nothing about agents, prompts or tools.
Retries only transient failures (timeouts, connection errors, 408/409/429/5xx); everything else
is a configuration problem and fails fast.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Awaitable, Callable, Sequence
from typing import TYPE_CHECKING, Any, cast

import openai
from openai import AsyncOpenAI

from support_agent.agent.contracts.llm import (
    LLMConfigError,
    LLMResult,
    LLMToolCall,
    LLMUnavailable,
    Message,
    ToolDefinition,
    Usage,
)
from support_agent.core.logging import get_logger

if TYPE_CHECKING:
    from openai.types.chat import ChatCompletion
    from openai.types.completion_usage import CompletionUsage

    from support_agent.core.config import Settings

log = get_logger()

_MAX_BACKOFF_SECONDS = 4.0


def _is_retryable_status(status: int) -> bool:
    return status in {408, 409, 429} or status >= 500


def _cost(usage: CompletionUsage | None) -> float:
    # `total_cost` is a router extension, not part of the OpenAI schema.
    raw = getattr(usage, "total_cost", None)
    try:
        return float(raw) if raw is not None else 0.0
    except (TypeError, ValueError):
        return 0.0


class OpenAIClient:
    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str,
        temperature: float = 0.0,
        max_tokens: int = 600,
        timeout_seconds: float = 20.0,
        max_retries: int = 2,
        backoff_base_seconds: float = 0.5,
        client: AsyncOpenAI | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
        jitter: Callable[[], float] = random.random,
    ) -> None:
        self._model = model
        self._has_key = bool(api_key)
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._timeout = timeout_seconds
        self._max_retries = max_retries
        self._backoff_base = backoff_base_seconds
        self._sleep = sleep
        self._clock = clock
        self._jitter = jitter
        # We own retries, so the SDK's own are off. A placeholder key keeps construction
        # possible without a secret (tests, CI); calls fail with a clear error instead.
        self._client = client or AsyncOpenAI(
            api_key=api_key or "unset", base_url=base_url, max_retries=0
        )

    @classmethod
    def from_settings(cls, settings: Settings) -> OpenAIClient:
        return cls(
            model=settings.llm_model,
            api_key=settings.llm_api_key.get_secret_value(),
            base_url=settings.llm_base_url,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            timeout_seconds=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )

    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolDefinition] | None = None,
        *,
        deadline: float | None = None,
    ) -> LLMResult:
        self._require_key()
        request = self._request(messages, tools)
        last_error: Exception | None = None

        for attempt in range(self._max_retries + 1):
            timeout = self._attempt_timeout(deadline)
            started = self._clock()
            try:
                response = cast(
                    "ChatCompletion",
                    await self._client.with_options(timeout=timeout).chat.completions.create(
                        **request
                    ),
                )
            except openai.APIStatusError as exc:
                if not _is_retryable_status(exc.status_code):
                    log.error(
                        "llm.rejected", status=exc.status_code, code=getattr(exc, "code", None)
                    )
                    raise LLMConfigError(self._rejected(exc.status_code)) from exc
                last_error, reason = exc, f"http_{exc.status_code}"
            except openai.APIConnectionError as exc:
                last_error, reason = exc, type(exc).__name__
            else:
                result = self._to_result(response, self._clock() - started)
                log.info(
                    "llm.call",
                    model=result.model,
                    attempt=attempt + 1,
                    latency_s=round(result.latency_seconds, 3),
                    prompt_tokens=result.usage.prompt_tokens,
                    completion_tokens=result.usage.completion_tokens,
                    cost=result.usage.cost,
                    finish_reason=result.finish_reason,
                    tool_calls=len(result.tool_calls),
                )
                return result

            if attempt == self._max_retries:
                break
            delay = self._backoff(attempt)
            if deadline is not None and self._clock() + delay >= deadline:
                break
            log.warning("llm.retry", attempt=attempt + 1, reason=reason, delay_s=round(delay, 3))
            await self._sleep(delay)

        raise LLMUnavailable("The language model is not responding.") from last_error

    async def verify(self) -> None:
        """Startup check: key present, provider reachable, model offered.

        Raises LLMConfigError for a bad key or an unknown model, LLMUnavailable if the provider
        cannot be reached. The caller decides whether either is fatal.
        """
        self._require_key()
        try:
            page = await self._client.with_options(timeout=self._timeout).models.list()
        except openai.APIStatusError as exc:
            if exc.status_code in {404, 405, 501}:
                log.warning("llm.verify_skipped", status=exc.status_code)
                return
            if _is_retryable_status(exc.status_code):
                raise LLMUnavailable("The language model is not responding.") from exc
            raise LLMConfigError(self._rejected(exc.status_code)) from exc
        except openai.APIConnectionError as exc:
            raise LLMUnavailable("Could not reach the LLM provider.") from exc
        if self._model not in {m.id for m in page.data}:
            raise LLMConfigError(f"Model {self._model!r} is not offered by the provider.")

    # -- internals ---------------------------------------------------------------------------

    def _require_key(self) -> None:
        if not self._has_key:
            raise LLMConfigError("LLM_API_KEY is not set.")

    def _request(
        self, messages: Sequence[Message], tools: Sequence[ToolDefinition] | None
    ) -> dict[str, Any]:
        request: dict[str, Any] = {
            "model": self._model,
            "messages": list(messages),
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
        }
        if tools:
            request["tools"] = list(tools)
            request["tool_choice"] = "auto"
            request["parallel_tool_calls"] = False  # one action per step
        return request

    def _attempt_timeout(self, deadline: float | None) -> float:
        if deadline is None:
            return self._timeout
        remaining = deadline - self._clock()
        if remaining <= 0:
            raise LLMUnavailable("The turn deadline passed before the model call.")
        return min(self._timeout, remaining)

    def _backoff(self, attempt: int) -> float:
        base = min(self._backoff_base * 2**attempt, _MAX_BACKOFF_SECONDS)
        return float(base * (0.5 + self._jitter()))

    @staticmethod
    def _rejected(status: int) -> str:
        return (
            f"The provider rejected the request (HTTP {status}). "
            "Check LLM_API_KEY, LLM_MODEL and LLM_BASE_URL."
        )

    def _to_result(self, response: ChatCompletion, latency: float) -> LLMResult:
        if not response.choices:
            raise LLMUnavailable("The provider returned no choices.")
        choice = response.choices[0]
        calls = tuple(
            LLMToolCall(id=tc.id, name=tc.function.name, arguments=tc.function.arguments)
            for tc in (choice.message.tool_calls or [])
            if tc.type == "function"
        )
        usage = response.usage
        return LLMResult(
            content=choice.message.content,
            tool_calls=calls,
            finish_reason=choice.finish_reason,
            usage=Usage(
                prompt_tokens=usage.prompt_tokens if usage else 0,
                completion_tokens=usage.completion_tokens if usage else 0,
                cost=_cost(usage),
            ),
            model=response.model or self._model,
            latency_seconds=latency,
        )
