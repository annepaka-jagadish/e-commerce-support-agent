import pytest
from pydantic import BaseModel

from support_agent.agent.tools.base import (
    Risk,
    Tool,
    ToolInput,
    ToolOutput,
    max_risk,
    validate_tool_class,
)
from support_agent.agent.tools.errors import ToolContractError


class _In(ToolInput):
    order_id: str


class _Out(ToolOutput):
    ok: bool = True


class _Good(Tool[_In, _Out]):
    name = "good_tool"
    description = "A fine tool."
    input_model = _In

    async def run(self, args, ctx):
        return _Out()


def test_good_tool_passes():
    validate_tool_class(_Good)


def test_default_risk_is_read():
    assert _Good.risk is Risk.READ


def test_missing_description_fails():
    class T(_Good):
        description = "  "

    with pytest.raises(ToolContractError, match="description"):
        validate_tool_class(T)


def test_bad_name_fails():
    class T(_Good):
        name = "Bad-Name"

    with pytest.raises(ToolContractError, match="name"):
        validate_tool_class(T)


def test_input_model_must_forbid_extras():
    class Loose(BaseModel):
        order_id: str

    class T(_Good):
        input_model = Loose  # type: ignore[assignment]

    with pytest.raises(ToolContractError, match="forbid"):
        validate_tool_class(T)


def test_input_model_must_not_accept_customer_id():
    class Leaky(ToolInput):
        customer_id: str

    class T(_Good):
        input_model = Leaky

    with pytest.raises(ToolContractError, match="identity"):
        validate_tool_class(T)


def test_risk_must_be_enum_member():
    class T(_Good):
        risk = "read"  # type: ignore[assignment]

    with pytest.raises(ToolContractError, match="risk"):
        validate_tool_class(T)


def test_max_risk_picks_higher():
    assert max_risk(Risk.READ, Risk.WRITE_HIGH) is Risk.WRITE_HIGH
    assert max_risk(Risk.WRITE_LOW, Risk.READ) is Risk.WRITE_LOW
    assert max_risk(Risk.READ, Risk.READ) is Risk.READ
