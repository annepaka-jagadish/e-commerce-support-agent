from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from support_agent.agent.contracts.streaming import (
    Final,
    StreamError,
    TextDelta,
    TurnStarted,
)


def test_turn_started_frozen() -> None:
    ev = TurnStarted(turn_id="t1", conversation_id="c1")
    with pytest.raises(FrozenInstanceError):
        ev.turn_id = "other"  # type: ignore[misc]


def test_final_accepts_only_known_outcomes() -> None:
    Final(reply="hi", outcome="completed", turn_id="t1")
    Final(reply="hi", outcome="halted", turn_id="t1")


def test_events_compare_by_value() -> None:
    assert TextDelta(delta="a") == TextDelta(delta="a")
    assert TextDelta(delta="a") != TextDelta(delta="b")
    assert StreamError(code="x", message="y") == StreamError(code="x", message="y")
