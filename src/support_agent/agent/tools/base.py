"""Tool base class, risk levels, and the registration-time safety contract.

A tool author declares `name`, `description`, `input_model`, `risk`, and implements
`run()`. Validation, authz, risk gating, timeouts, audit and error shaping are the
gateway's job (Phase 2), not the tool's.
"""

import re
from abc import ABC, abstractmethod
from enum import StrEnum
from typing import ClassVar

from pydantic import BaseModel, ConfigDict

from support_agent.agent.tools.context import ToolContext
from support_agent.agent.tools.errors import ToolContractError

# Identity must never be a model-supplied argument.
FORBIDDEN_ARG_NAMES = frozenset(
    {"customer_id", "ecom_customer_id", "user_id", "conversation_id", "actor"}
)
_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{2,63}$")


class Risk(StrEnum):
    READ = "read"
    WRITE_LOW = "write_low"
    WRITE_HIGH = "write_high"

    @property
    def rank(self) -> int:
        return _RISK_RANK[self]


_RISK_RANK = {Risk.READ: 0, Risk.WRITE_LOW: 1, Risk.WRITE_HIGH: 2}


def max_risk(a: Risk, b: Risk) -> Risk:
    return a if a.rank >= b.rank else b


class ToolInput(BaseModel):
    """Base for every tool's input model: unknown fields are rejected."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ToolOutput(BaseModel):
    """Base for every tool's output model. `truncated` is lifted into the observation."""

    model_config = ConfigDict(extra="forbid")

    truncated: bool = False


class Tool[In: ToolInput, Out: ToolOutput](ABC):
    name: ClassVar[str]
    description: ClassVar[str]
    input_model: ClassVar[type[ToolInput]]
    risk: ClassVar[Risk] = Risk.READ
    requires_linked_account: ClassVar[bool] = True
    timeout_seconds: ClassVar[float | None] = None  # None -> gateway default for the risk

    async def precheck(self, args: In, ctx: ToolContext) -> None:  # noqa: B027
        """Optional read-only business-rule check. Raise ToolRefusal to deny."""

    def assess_risk(self, args: In, ctx: ToolContext) -> Risk:
        """Optional dynamic risk. The gateway uses max(static risk, this)."""
        return self.risk

    @abstractmethod
    async def run(self, args: In, ctx: ToolContext) -> Out: ...


def validate_tool_class(cls: type[Tool]) -> None:
    """Enforce the safety contract. Called by the registry on every register()."""
    name = getattr(cls, "name", None)
    if not isinstance(name, str) or not _NAME_RE.match(name):
        raise ToolContractError(f"{cls.__name__}: `name` must match {_NAME_RE.pattern}")

    description = getattr(cls, "description", None)
    if not isinstance(description, str) or not description.strip():
        raise ToolContractError(f"{name}: `description` is required")

    model = getattr(cls, "input_model", None)
    if not (isinstance(model, type) and issubclass(model, BaseModel)):
        raise ToolContractError(f"{name}: `input_model` must be a Pydantic model class")
    if model.model_config.get("extra") != "forbid":
        raise ToolContractError(f"{name}: input_model must set extra='forbid'")
    leaked = FORBIDDEN_ARG_NAMES & set(model.model_fields)
    if leaked:
        raise ToolContractError(
            f"{name}: input_model must not accept identity fields: {sorted(leaked)}"
        )

    if not isinstance(getattr(cls, "risk", None), Risk):
        raise ToolContractError(f"{name}: `risk` must be a Risk member")
