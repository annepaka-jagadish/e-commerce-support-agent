from support_agent.agent.tools.base import FORBIDDEN_ARG_NAMES, Risk, validate_tool_class
from support_agent.agent.tools.catalog import ALL_TOOLS, build_registry


def test_catalog_registers_the_three_read_tools():
    assert build_registry().names() == ["get_order_status", "list_orders", "track_shipment"]


def test_every_catalog_tool_obeys_the_safety_contract():
    for tool_cls in ALL_TOOLS:
        validate_tool_class(tool_cls)
        assert tool_cls.input_model.model_config["extra"] == "forbid"
        assert not FORBIDDEN_ARG_NAMES & set(tool_cls.input_model.model_fields)
        assert tool_cls.risk is Risk.READ


def test_llm_specs_expose_no_identity_fields():
    for spec in build_registry().specs():
        props = set(spec.input_schema.get("properties", {}))
        assert not FORBIDDEN_ARG_NAMES & props
