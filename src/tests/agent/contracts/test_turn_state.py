from __future__ import annotations

from support_agent.agent.contracts.state import TurnEnv, TurnState, initial_state


def test_initial_state_has_every_field_zeroed():
    state = initial_state()
    assert set(state) == set(TurnState.__annotations__)
    assert state["items"] == []
    assert state["call_counts"] == {}
    assert state["pending_call"] is None
    assert state["final_reply"] is None
    assert state["halt_reason"] is None
    for name in (
        "llm_calls",
        "tool_calls",
        "tool_failures",
        "consecutive_invalid",
        "prompt_tokens",
        "completion_tokens",
    ):
        assert state[name] == 0
    assert state["total_cost"] == 0.0


def test_each_turn_gets_its_own_mutable_containers():
    first, second = initial_state(), initial_state()
    first["items"].append("x")
    first["call_counts"]["k"] = 1
    assert second["items"] == []
    assert second["call_counts"] == {}


def test_state_and_env_carry_no_identity_fields():
    forbidden = ("user", "customer", "ctx", "identity", "auth", "jwt")
    state_keys = " ".join(TurnState.__annotations__)
    assert not any(word in state_keys for word in forbidden)
    assert "tool_ctx" in TurnEnv.__annotations__  # identity lives only in the env
