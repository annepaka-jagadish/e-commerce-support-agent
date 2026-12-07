import pytest
from pydantic import TypeAdapter, ValidationError

from support_agent.agent.tools.schemas import (
    DeniedObservation,
    Observation,
    OkObservation,
    ToolCallAction,
)

_adapter = TypeAdapter(Observation)


def test_observation_union_discriminates_on_status():
    parsed = _adapter.validate_python(
        {"status": "denied", "tool": "t", "code": "X", "message": "no"}
    )
    assert isinstance(parsed, DeniedObservation)
    parsed = _adapter.validate_python({"status": "ok", "tool": "t", "data": {}})
    assert isinstance(parsed, OkObservation)


def test_unknown_status_rejected():
    with pytest.raises(ValidationError):
        _adapter.validate_python({"status": "weird", "tool": "t"})


def test_action_rejects_extra_fields():
    with pytest.raises(ValidationError):
        ToolCallAction.model_validate(
            {"name": "get_order_status", "arguments": {}, "customer_id": "CUS-X"}
        )


def test_action_defaults():
    action = ToolCallAction(name="list_orders")
    assert action.type == "call_tool"
    assert action.arguments == {}


def test_cached_copy_keeps_data():
    obs = OkObservation(tool="t", data={"a": 1})
    copy = obs.model_copy(update={"cached": True})
    assert copy.cached is True and copy.data == {"a": 1} and obs.cached is False
