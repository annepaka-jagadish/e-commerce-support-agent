from support_agent.agent.actions.parser import parse_action
from support_agent.agent.contracts.actions import (
    InvalidAction,
    InvalidReason,
    RetrieveAction,
)
from support_agent.agent.contracts.llm import LLMResult, LLMToolCall, Usage


def _result(*calls: LLMToolCall) -> LLMResult:
    return LLMResult(
        content=None,
        tool_calls=tuple(calls),
        finish_reason="stop",
        usage=Usage(),
        model="t",
        latency_seconds=0.0,
    )


def test_retrieve_intercepted_before_known_tools() -> None:
    call = LLMToolCall(id="x", name="retrieve", arguments='{"queries": ["return"]}')
    action = parse_action(
        _result(call), known_tools={"list_orders"}, retrieval_tool_name="retrieve"
    )
    assert isinstance(action, RetrieveAction)


def test_retrieve_treated_as_unknown_when_not_configured() -> None:
    call = LLMToolCall(id="x", name="retrieve", arguments='{"queries": ["a"]}')
    action = parse_action(_result(call), known_tools=set(), retrieval_tool_name=None)
    assert isinstance(action, InvalidAction)
    assert action.reason == InvalidReason.UNKNOWN_TOOL


def test_different_name_still_unknown_tool() -> None:
    call = LLMToolCall(id="x", name="retrieve", arguments='{"queries": ["a"]}')
    action = parse_action(_result(call), known_tools=set(), retrieval_tool_name="kb")
    assert isinstance(action, InvalidAction)
    assert action.reason == InvalidReason.UNKNOWN_TOOL


def test_bad_retrieve_arguments() -> None:
    call = LLMToolCall(id="x", name="retrieve", arguments='{"queries": []}')
    action = parse_action(_result(call), known_tools=set(), retrieval_tool_name="retrieve")
    assert isinstance(action, InvalidAction)
    assert action.reason == InvalidReason.BAD_ARGUMENTS


def test_one_action_per_step_preserved() -> None:
    calls = (
        LLMToolCall(id="1", name="retrieve", arguments='{"queries": ["a"]}'),
        LLMToolCall(id="2", name="list_orders", arguments="{}"),
    )
    action = parse_action(
        _result(*calls), known_tools={"list_orders"}, retrieval_tool_name="retrieve"
    )
    assert isinstance(action, InvalidAction)
    assert action.reason == InvalidReason.MULTIPLE_TOOL_CALLS
