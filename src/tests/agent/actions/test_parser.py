from __future__ import annotations

import pytest

from support_agent.agent.actions.parser import parse_action
from support_agent.agent.contracts.actions import (
    CallToolAction,
    InvalidAction,
    InvalidReason,
    RespondAction,
)
from support_agent.agent.contracts.llm import LLMResult, LLMToolCall, Usage

KNOWN = {"get_order_status", "list_orders", "track_shipment"}


def result(
    content: str | None = None,
    calls: tuple[LLMToolCall, ...] = (),
    finish_reason: str | None = "stop",
) -> LLMResult:
    return LLMResult(
        content=content,
        tool_calls=calls,
        finish_reason=finish_reason,
        usage=Usage(),
        model="test",
        latency_seconds=0.0,
    )


def call(
    name: str = "get_order_status",
    arguments: str = '{"order_id": "ORD-ABC12345"}',
    id: str = "call_1",
) -> LLMToolCall:
    return LLMToolCall(id=id, name=name, arguments=arguments)


def invalid(action: object) -> InvalidAction:
    assert isinstance(action, InvalidAction)
    return action


def test_text_reply_becomes_respond_and_is_stripped() -> None:
    action = parse_action(result(content="  Your order is on the way.\n"), KNOWN)
    assert action == RespondAction(text="Your order is on the way.")


@pytest.mark.parametrize("content", [None, "", "   \n"])
def test_empty_output_is_invalid(content: str | None) -> None:
    assert (
        invalid(parse_action(result(content=content), KNOWN)).reason == InvalidReason.EMPTY_OUTPUT
    )


def test_single_tool_call_becomes_call_tool() -> None:
    action = parse_action(result(calls=(call(),)), KNOWN)
    assert isinstance(action, CallToolAction)
    assert action.call_id == "call_1"
    assert action.call.name == "get_order_status"
    assert action.call.arguments == {"order_id": "ORD-ABC12345"}


def test_text_next_to_a_tool_call_is_dropped() -> None:
    action = parse_action(result(content="Let me check that.", calls=(call(),)), KNOWN)
    assert isinstance(action, CallToolAction)


@pytest.mark.parametrize("arguments", ["", "   "])
def test_empty_arguments_mean_no_arguments(arguments: str) -> None:
    action = parse_action(result(calls=(call("list_orders", arguments),)), KNOWN)
    assert isinstance(action, CallToolAction)
    assert action.call.arguments == {}


def test_two_tool_calls_are_invalid() -> None:
    action = parse_action(result(calls=(call(id="a"), call(id="b"))), KNOWN)
    assert invalid(action).reason == InvalidReason.MULTIPLE_TOOL_CALLS


def test_unknown_tool_is_invalid_lists_names_and_does_not_echo_the_name() -> None:
    action = invalid(parse_action(result(calls=(call("drop_all_tables"),)), KNOWN))
    assert action.reason == InvalidReason.UNKNOWN_TOOL
    assert "drop_all_tables" not in action.notice
    assert "get_order_status" in action.notice
    assert "list_orders" in action.notice


@pytest.mark.parametrize("arguments", ["{not json", "[1, 2]", "null", '"text"', "42"])
def test_arguments_that_are_not_a_json_object_are_invalid(arguments: str) -> None:
    action = parse_action(result(calls=(call(arguments=arguments),)), KNOWN)
    assert invalid(action).reason == InvalidReason.BAD_ARGUMENTS


@pytest.mark.parametrize("bad", [call(id=""), call(name="")])
def test_missing_id_or_name_is_malformed(bad: LLMToolCall) -> None:
    action = parse_action(result(calls=(bad,)), KNOWN)
    assert invalid(action).reason == InvalidReason.MALFORMED_TOOL_CALL


def test_truncated_output_is_invalid_even_with_text_or_a_tool_call() -> None:
    with_text = parse_action(result(content="Your order is", finish_reason="length"), KNOWN)
    with_call = parse_action(result(calls=(call(),), finish_reason="length"), KNOWN)
    assert invalid(with_text).reason == InvalidReason.TRUNCATED
    assert invalid(with_call).reason == InvalidReason.TRUNCATED


def test_content_filter_is_invalid() -> None:
    action = parse_action(result(content="x", finish_reason="content_filter"), KNOWN)
    assert invalid(action).reason == InvalidReason.CONTENT_FILTERED


def test_the_parser_does_not_police_identity_arguments() -> None:
    # Rejecting identity fields is the gateway's job; the parser passes arguments through.
    action = parse_action(result(calls=(call(arguments='{"customer_id": "CUS-1"}'),)), KNOWN)
    assert isinstance(action, CallToolAction)
    assert action.call.arguments == {"customer_id": "CUS-1"}


def test_every_notice_is_short_and_free_of_unfilled_placeholders() -> None:
    for reason in InvalidReason:
        action = invalid(
            parse_action(result(calls=(call("nope"),)), KNOWN)
            if reason == InvalidReason.UNKNOWN_TOOL
            else _make(reason)
        )
        assert action.reason == reason
        assert "{" not in action.notice
        assert len(action.notice) < 200


def _make(reason: InvalidReason) -> InvalidAction:
    from support_agent.agent.actions import parser

    return parser._invalid(reason)
