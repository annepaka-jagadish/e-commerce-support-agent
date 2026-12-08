"""Fixed replies for a halted turn. No model call, no tool data, no promises.

Escalation does not exist yet, so these never say a person will follow up. When the escalate
action lands, the fallback node calls it and the wording changes. English only for now.
"""

from __future__ import annotations

from support_agent.agent.contracts.halt import HaltReason

_GENERIC = (
    "Sorry, I wasn't able to complete that request here. "
    "Please try again, or rephrase what you need help with."
)
_TIMEOUT = "Sorry, that is taking longer than expected, so I had to stop. Please try again."

_REPLIES: dict[HaltReason, str] = {
    HaltReason.TIMEOUT: _TIMEOUT,
    HaltReason.MAX_STEPS: _GENERIC,
    HaltReason.MAX_TOOL_CALLS: _GENERIC,
    HaltReason.REPEATED_CALLS: _GENERIC,
    HaltReason.TOOL_FAILURES: _GENERIC,
    HaltReason.TOO_MANY_INVALID: _GENERIC,
    HaltReason.TOKEN_BUDGET: _GENERIC,
}


def fallback_reply(reason: HaltReason) -> str:
    return _REPLIES[reason]
