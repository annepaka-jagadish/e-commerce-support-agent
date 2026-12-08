from __future__ import annotations

import re

import pytest

from support_agent.agent.contracts.halt import HaltReason
from support_agent.agent.guards.fallback_replies import fallback_reply

PROMISES = re.compile(
    r"human|agent will|someone|team|follow up|follow-up|contact you|call you|escalat|ticket",
    re.IGNORECASE,
)


@pytest.mark.parametrize("reason", list(HaltReason))
def test_every_halt_reason_has_a_reply(reason: HaltReason) -> None:
    assert fallback_reply(reason).strip()


@pytest.mark.parametrize("reason", list(HaltReason))
def test_replies_make_no_promises_about_people_or_follow_up(reason: HaltReason) -> None:
    assert not PROMISES.search(fallback_reply(reason))


@pytest.mark.parametrize("reason", list(HaltReason))
def test_replies_are_short_and_contain_no_data_or_placeholders(reason: HaltReason) -> None:
    text = fallback_reply(reason)
    assert len(text) < 200
    assert not re.search(r"[{}<>\d]", text)


def test_timeout_has_its_own_wording() -> None:
    assert fallback_reply(HaltReason.TIMEOUT) != fallback_reply(HaltReason.MAX_STEPS)
