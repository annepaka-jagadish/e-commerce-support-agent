import pytest

from support_agent.agent.tools.base import Tool, ToolInput, ToolOutput
from support_agent.agent.tools.errors import ToolContractError
from support_agent.agent.tools.registry import ToolRegistry


class _In(ToolInput):
    order_id: str


class _Out(ToolOutput):
    ok: bool = True


class _A(Tool[_In, _Out]):
    name = "tool_a"
    description = "Tool A."
    input_model = _In

    async def run(self, args, ctx):
        return _Out()


class _B(_A):
    name = "tool_b"
    description = "Tool B."


def test_register_and_get():
    reg = ToolRegistry([_A()])
    assert "tool_a" in reg
    assert len(reg) == 1
    assert reg.get("tool_a") is not None
    assert reg.get("nope") is None


def test_duplicate_name_rejected():
    reg = ToolRegistry([_A()])
    with pytest.raises(ToolContractError, match="duplicate"):
        reg.register(_A())


def test_contract_violation_rejected_at_registration():
    class Bad(_A):
        description = ""

    with pytest.raises(ToolContractError):
        ToolRegistry([Bad()])


def test_names_sorted():
    assert ToolRegistry([_B(), _A()]).names() == ["tool_a", "tool_b"]


def test_specs_are_llm_ready_and_have_no_identity_fields():
    (spec,) = ToolRegistry([_A()]).specs()
    assert spec.name == "tool_a"
    assert spec.risk.value == "read"
    assert "order_id" in spec.input_schema["properties"]
    assert "customer_id" not in spec.input_schema["properties"]
