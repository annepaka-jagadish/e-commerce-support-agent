from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from openai import AsyncOpenAI

from support_agent.agent.contracts.llm import LLMConfigError, LLMUnavailable
from support_agent.agent.llm.openai_client import OpenAIClient

MESSAGES = [{"role": "user", "content": "hi"}]
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_order_status",
            "description": "Order status",
            "parameters": {"type": "object", "properties": {}},
        },
    }
]


def completion(
    content: str | None = None, tool_calls: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": "c1",
        "object": "chat.completion",
        "created": 0,
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls" if tool_calls else "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
            "total_cost": 1.5e-05,
        },
    }


def tool_call(arguments: str = '{"order_id":"ORD-ABC12345"}') -> dict[str, Any]:
    return {
        "id": "call_1",
        "type": "function",
        "function": {"name": "get_order_status", "arguments": arguments},
    }


def ok(**kwargs: Any) -> httpx.Response:
    return httpx.Response(200, json=completion(**kwargs))


def error(status: int) -> httpx.Response:
    return httpx.Response(status, json={"error": {"message": "nope", "type": "err"}})


class Script:
    """Scripted transport: returns or raises each step in order, records requests and sleeps."""

    def __init__(self, *steps: httpx.Response | Exception) -> None:
        self.steps = list(steps)
        self.requests: list[httpx.Request] = []
        self.sleeps: list[float] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step

    async def sleep(self, delay: float) -> None:
        self.sleeps.append(delay)

    @property
    def body(self) -> dict[str, Any]:
        return json.loads(self.requests[-1].content)


def make_client(
    script: Script, *, api_key: str = "test-key", max_retries: int = 2, clock: Any = None
) -> OpenAIClient:
    http = httpx.AsyncClient(transport=httpx.MockTransport(script))
    sdk = AsyncOpenAI(
        api_key="test-key", base_url="https://llm.test/v1", http_client=http, max_retries=0
    )
    extra = {"clock": clock} if clock else {}
    return OpenAIClient(
        model="test-model",
        api_key=api_key,
        base_url="https://llm.test/v1",
        temperature=0.0,
        max_tokens=50,
        timeout_seconds=5.0,
        max_retries=max_retries,
        backoff_base_seconds=0.1,
        client=sdk,
        sleep=script.sleep,
        jitter=lambda: 0.5,
        **extra,
    )


async def test_text_reply_is_parsed() -> None:
    script = Script(ok(content="Hello!"))
    result = await make_client(script).complete(MESSAGES)
    assert result.content == "Hello!"
    assert result.tool_calls == ()
    assert result.finish_reason == "stop"
    assert result.usage.prompt_tokens == 10
    assert result.usage.completion_tokens == 5
    assert result.usage.cost == pytest.approx(1.5e-05)


async def test_tool_call_keeps_raw_arguments() -> None:
    script = Script(ok(tool_calls=[tool_call("{not json")]))
    result = await make_client(script).complete(MESSAGES, TOOLS)
    (call,) = result.tool_calls
    assert (call.id, call.name, call.arguments) == ("call_1", "get_order_status", "{not json")


async def test_request_with_tools_forces_one_action_and_is_deterministic() -> None:
    script = Script(ok(content="x"))
    await make_client(script).complete(MESSAGES, TOOLS)
    body = script.body
    assert body["model"] == "test-model"
    assert body["temperature"] == 0.0
    assert body["max_tokens"] == 50
    assert body["tools"] == TOOLS
    assert body["tool_choice"] == "auto"
    assert body["parallel_tool_calls"] is False


async def test_request_without_tools_omits_tool_fields() -> None:
    script = Script(ok(content="x"))
    await make_client(script).complete(MESSAGES)
    assert not {"tools", "tool_choice", "parallel_tool_calls"} & script.body.keys()


@pytest.mark.parametrize("status", [429, 500, 503])
async def test_transient_http_errors_are_retried(status: int) -> None:
    script = Script(error(status), ok(content="back"))
    result = await make_client(script).complete(MESSAGES)
    assert result.content == "back"
    assert len(script.requests) == 2
    assert script.sleeps == [pytest.approx(0.1)]


async def test_connection_errors_are_retried() -> None:
    script = Script(httpx.ConnectError("boom"), ok(content="back"))
    result = await make_client(script).complete(MESSAGES)
    assert result.content == "back"
    assert len(script.requests) == 2


async def test_gives_up_after_max_retries() -> None:
    script = Script(error(500), error(500), error(500))
    with pytest.raises(LLMUnavailable):
        await make_client(script, max_retries=2).complete(MESSAGES)
    assert len(script.requests) == 3
    assert len(script.sleeps) == 2


@pytest.mark.parametrize("status", [400, 401, 404])
async def test_config_errors_are_not_retried(status: int) -> None:
    script = Script(error(status))
    with pytest.raises(LLMConfigError) as info:
        await make_client(script).complete(MESSAGES)
    assert len(script.requests) == 1
    assert script.sleeps == []
    assert "test-key" not in str(info.value)


async def test_empty_api_key_fails_before_any_request() -> None:
    script = Script()
    with pytest.raises(LLMConfigError):
        await make_client(script, api_key="").complete(MESSAGES)
    assert script.requests == []


async def test_expired_deadline_makes_no_request() -> None:
    script = Script()
    client = make_client(script, clock=lambda: 100.0)
    with pytest.raises(LLMUnavailable):
        await client.complete(MESSAGES, deadline=99.0)
    assert script.requests == []


async def test_retry_is_skipped_when_backoff_would_pass_the_deadline() -> None:
    script = Script(error(500), ok(content="never reached"))
    client = make_client(script, clock=lambda: 100.0)
    with pytest.raises(LLMUnavailable):
        await client.complete(MESSAGES, deadline=100.05)
    assert len(script.requests) == 1
    assert script.sleeps == []


async def test_response_without_choices_is_unavailable() -> None:
    body = completion(content="x")
    body["choices"] = []
    with pytest.raises(LLMUnavailable):
        await make_client(Script(httpx.Response(200, json=body))).complete(MESSAGES)


def models_response(*ids: str) -> httpx.Response:
    data = [{"id": i, "object": "model", "created": 0, "owned_by": "x"} for i in ids]
    return httpx.Response(200, json={"object": "list", "data": data})


async def test_verify_accepts_an_offered_model() -> None:
    await make_client(Script(models_response("other", "test-model"))).verify()


async def test_verify_rejects_an_unknown_model() -> None:
    with pytest.raises(LLMConfigError, match="not offered"):
        await make_client(Script(models_response("other"))).verify()


async def test_verify_rejects_a_bad_key() -> None:
    with pytest.raises(LLMConfigError):
        await make_client(Script(error(401))).verify()


async def test_verify_is_skipped_when_provider_has_no_model_listing() -> None:
    await make_client(Script(error(404))).verify()
