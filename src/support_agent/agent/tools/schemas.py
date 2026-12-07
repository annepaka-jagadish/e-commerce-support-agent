"""Action and observation types: the wire contract between the agent loop and the gateway.

The LLM (via the runtime) produces a `ToolCallAction`. The gateway always answers
with exactly one `Observation`, never an exception.
"""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ToolCallAction(_Base):
    """What the model asks for. Identity is deliberately absent: it comes from ToolContext."""

    type: Literal["call_tool"] = "call_tool"
    name: str = Field(min_length=1, max_length=64)
    arguments: dict[str, Any] = Field(default_factory=dict)


class FieldError(_Base):
    """One validation problem, safe to show to the model (no input echo)."""

    field: str
    problem: str


class OkObservation(_Base):
    status: Literal["ok"] = "ok"
    tool: str
    data: dict[str, Any]
    cached: bool = False
    truncated: bool = False
    note: str | None = None


class DeniedObservation(_Base):
    status: Literal["denied"] = "denied"
    tool: str
    code: str
    message: str


class InvalidObservation(_Base):
    status: Literal["invalid"] = "invalid"
    tool: str
    code: str
    message: str
    errors: list[FieldError] = Field(default_factory=list)


class ErrorObservation(_Base):
    status: Literal["error"] = "error"
    tool: str
    code: str
    message: str
    retryable: bool = False


class NeedsApprovalObservation(_Base):
    """Unreachable in this slice. The write slice turns the approval path on."""

    status: Literal["needs_approval"] = "needs_approval"
    tool: str
    fingerprint: str
    summary: str


Observation = Annotated[
    OkObservation
    | DeniedObservation
    | InvalidObservation
    | ErrorObservation
    | NeedsApprovalObservation,
    Field(discriminator="status"),
]
