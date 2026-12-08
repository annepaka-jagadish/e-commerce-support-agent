from __future__ import annotations

from types import SimpleNamespace

import pytest

from support_agent.agent.adapters.gateway_executor import GatewayExecutor
from support_agent.agent.tools.audit import NoopAuditSink
from support_agent.agent.tools.base import FORBIDDEN_ARG_NAMES
from support_agent.agent.tools.catalog import build_registry
from support_agent.agent.tools.gateway import ToolGateway
from support_agent.agent.tools.schemas import (
    DeniedObservation,
    ErrorObservation,
    FieldError,
    InvalidObservation,
    OkObservation,
    ToolCallAction,
)

SPEC = SimpleNamespace(
    name="get_order_status",
    description="Get the status of one order.",
    input_schema={
        "title": "GetOrderStatusIn",
        "type": "object",
        "properties": {"order_id": {"type": "string"}},
        "required": ["order_id"],
        "additionalProperties": False,
    },
    risk="read",
)


class FakeGateway:
    def __init__(self, observation=None):
        self.observation = observation
        self.calls = []

    def specs(self):
        return [SPEC]

    async def execute(self, action, ctx):
        self.calls.append((action, ctx))
        return self.observation


def test_definitions_use_the_provider_function_format():
    (definition,) = GatewayExecutor(FakeGateway()).tool_definitions()
    assert definition["type"] == "function"
    function = definition["function"]
    assert function["name"] == "get_order_status"
    assert function["description"] == "Get the status of one order."
    assert function["parameters"]["required"] == ["order_id"]
    assert function["parameters"]["additionalProperties"] is False


def test_the_schema_title_is_dropped_and_the_spec_is_not_mutated():
    (definition,) = GatewayExecutor(FakeGateway()).tool_definitions()
    assert "title" not in definition["function"]["parameters"]
    assert SPEC.input_schema["title"] == "GetOrderStatusIn"


OBSERVATIONS = [
    OkObservation(tool="t", data={"order_id": "ORD-1", "total_paise": 100}),
    DeniedObservation(tool="t", code="ORDER_NOT_FOUND", message="No such order."),
    InvalidObservation(
        tool="t",
        code="INVALID_ARGUMENTS",
        message="Bad arguments.",
        errors=[FieldError(field="order_id", problem="wrong format")],
    ),
    ErrorObservation(tool="t", code="TOOL_TIMEOUT", message="Too slow.", retryable=True),
]


@pytest.mark.parametrize("observation", OBSERVATIONS, ids=lambda o: o.status)
async def test_observations_become_plain_json_dicts_with_a_status(observation):
    executor = GatewayExecutor(FakeGateway(observation))
    result = await executor.execute(ToolCallAction(name="t", arguments={}), object())
    assert isinstance(result, dict)
    assert result["status"] == observation.status
    assert result == observation.model_dump(mode="json")


async def test_the_call_and_the_context_pass_straight_through():
    gateway = FakeGateway(OBSERVATIONS[0])
    ctx, call = object(), ToolCallAction(name="t", arguments={"order_id": "ORD-1"})
    await GatewayExecutor(gateway).execute(call, ctx)
    assert gateway.calls == [(call, ctx)]


def real_executor() -> GatewayExecutor:
    return GatewayExecutor(ToolGateway(build_registry(), NoopAuditSink()))


def test_the_real_tools_are_exposed_to_the_model():
    names = {d["function"]["name"] for d in real_executor().tool_definitions()}
    assert {"list_orders", "get_order_status", "track_shipment"} <= names


def test_no_real_tool_accepts_identity_and_all_forbid_extra_arguments():
    for definition in real_executor().tool_definitions():
        parameters = definition["function"]["parameters"]
        assert not set(parameters.get("properties", {})) & set(FORBIDDEN_ARG_NAMES)
        assert parameters.get("additionalProperties") is False
