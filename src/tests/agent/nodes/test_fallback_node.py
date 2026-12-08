from __future__ import annotations

import pytest

from support_agent.agent.contracts.halt import HaltReason
from support_agent.agent.contracts.state import initial_state
from support_agent.agent.guards.fallback_replies import fallback_reply
from support_agent.agent.nodes.fallback import fallback


@pytest.mark.parametrize("reason", list(HaltReason))
async def test_each_halt_reason_gets_its_fixed_reply(fx, reason):
    state = {**initial_state(), "halt_reason": reason}
    assert await fallback(state, fx.env()) == {"final_reply": fallback_reply(reason)}


async def test_running_without_a_halt_reason_is_a_programming_error(fx):
    with pytest.raises(RuntimeError):
        await fallback(initial_state(), fx.env())


@pytest.mark.parametrize("reason", list(HaltReason))
async def test_a_halt_reason_restored_as_a_plain_string_still_works(fx, reason):
    state = {**initial_state(), "halt_reason": reason.value}
    assert await fallback(state, fx.env()) == {"final_reply": fallback_reply(reason)}
