import pytest
from pydantic import SecretStr

from support_agent.core.config import get_settings
from support_agent.core.errors import (
    ConversationBusy,
    ConversationNotFound,
    ServiceUnavailable,
)


def test_agent_limits_are_consistent() -> None:
    s = get_settings()
    assert s.llm_timeout_seconds < s.agent_turn_timeout_seconds
    assert s.agent_max_tool_calls <= s.agent_max_steps
    assert s.agent_max_repeated_calls <= s.agent_max_steps
    assert s.history_window_turns >= 1


def test_api_key_never_appears_in_repr() -> None:
    s = get_settings().model_copy(update={"llm_api_key": SecretStr("topsecret")})
    assert "topsecret" not in repr(s)
    assert "topsecret" not in str(s)


@pytest.mark.parametrize(
    ("error", "code", "status"),
    [
        (ConversationNotFound, "CONVERSATION_NOT_FOUND", 404),
        (ConversationBusy, "CONVERSATION_BUSY", 409),
        (ServiceUnavailable, "SERVICE_UNAVAILABLE", 503),
    ],
)
def test_new_errors_map_as_designed(error: type, code: str, status: int) -> None:
    assert error.code == code
    assert error.http_status == status
