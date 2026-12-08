from __future__ import annotations

from support_agent.agent.guards.limits import TurnLimits
from support_agent.core.config import get_settings


def test_from_settings_copies_every_limit() -> None:
    s = get_settings()
    limits = TurnLimits.from_settings(s)
    assert limits.max_steps == s.agent_max_steps
    assert limits.max_tool_calls == s.agent_max_tool_calls
    assert limits.max_repeated_calls == s.agent_max_repeated_calls
    assert limits.max_tool_failures == s.agent_max_tool_failures
    assert limits.max_invalid_actions == s.agent_max_invalid_actions
    assert limits.token_budget == s.agent_token_budget
    assert limits.turn_timeout_seconds == s.agent_turn_timeout_seconds


def test_default_limits_leave_room_for_the_final_reply() -> None:
    limits = TurnLimits.from_settings(get_settings())
    assert limits.max_steps >= limits.max_tool_calls + 1
