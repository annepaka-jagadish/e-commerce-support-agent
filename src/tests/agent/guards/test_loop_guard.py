from __future__ import annotations

from dataclasses import replace

import pytest

from support_agent.agent.contracts.halt import HaltReason
from support_agent.agent.guards.limits import TurnLimits, TurnProgress
from support_agent.agent.guards.loop_guard import can_run_tool, check_limits

LIMITS = TurnLimits(
    max_steps=6,
    max_tool_calls=5,
    max_repeated_calls=3,
    max_tool_failures=2,
    max_invalid_actions=2,
    token_budget=20_000,
    turn_timeout_seconds=45.0,
)


def test_a_fresh_turn_is_fine() -> None:
    assert check_limits(TurnProgress(), LIMITS) is None


def test_a_typical_turn_is_fine() -> None:
    progress = TurnProgress(llm_calls=2, tool_calls=1, tokens=400, elapsed_seconds=3.0)
    assert check_limits(progress, LIMITS) is None


def test_five_tool_calls_still_leave_room_for_the_final_reply() -> None:
    # 5 model calls each chose a tool; the 6th call (the reply) must still be allowed.
    progress = TurnProgress(llm_calls=5, tool_calls=5)
    assert check_limits(progress, LIMITS) is None


@pytest.mark.parametrize(
    ("field", "below", "at", "reason"),
    [
        ("llm_calls", 5, 6, HaltReason.MAX_STEPS),
        ("tool_calls", 5, 6, HaltReason.MAX_TOOL_CALLS),
        ("max_repeats", 2, 3, HaltReason.REPEATED_CALLS),
        ("tool_failures", 1, 2, HaltReason.TOOL_FAILURES),
        ("consecutive_invalid", 1, 2, HaltReason.TOO_MANY_INVALID),
        ("tokens", 19_999, 20_000, HaltReason.TOKEN_BUDGET),
        ("elapsed_seconds", 44.9, 45.0, HaltReason.TIMEOUT),
    ],
)
def test_each_check_trips_exactly_at_its_boundary(
    field: str, below: float, at: float, reason: HaltReason
) -> None:
    assert check_limits(TurnProgress(**{field: below}), LIMITS) is None
    assert check_limits(TurnProgress(**{field: at}), LIMITS) is reason


def test_when_several_checks_trip_the_first_in_order_wins() -> None:
    progress = TurnProgress(
        llm_calls=99,
        tool_calls=99,
        max_repeats=99,
        tool_failures=99,
        consecutive_invalid=99,
        tokens=10**9,
        elapsed_seconds=999.0,
    )
    expected = [
        (HaltReason.MAX_STEPS, "llm_calls"),
        (HaltReason.MAX_TOOL_CALLS, "tool_calls"),
        (HaltReason.REPEATED_CALLS, "max_repeats"),
        (HaltReason.TOOL_FAILURES, "tool_failures"),
        (HaltReason.TOO_MANY_INVALID, "consecutive_invalid"),
        (HaltReason.TOKEN_BUDGET, "tokens"),
        (HaltReason.TIMEOUT, "elapsed_seconds"),
    ]
    for reason, field in expected:
        assert check_limits(progress, LIMITS) is reason
        progress = replace(progress, **{field: 0})
    assert check_limits(progress, LIMITS) is None


@pytest.mark.parametrize(("done", "allowed"), [(0, True), (4, True), (5, False), (6, False)])
def test_can_run_tool_blocks_the_call_beyond_the_limit(done: int, allowed: bool) -> None:
    assert can_run_tool(TurnProgress(tool_calls=done), LIMITS) is allowed


def test_limits_and_progress_are_immutable() -> None:
    with pytest.raises(AttributeError):
        LIMITS.max_steps = 99  # type: ignore[misc]
    with pytest.raises(AttributeError):
        TurnProgress().llm_calls = 1  # type: ignore[misc]
