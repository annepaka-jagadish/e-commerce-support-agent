"""ToolGateway: the single door between the agent loop and the business DB.

Pipeline (each step can short-circuit with an Observation):

  lookup -> validate -> ledger/cache -> authz -> [timeout: precheck -> risk gate -> run]
         -> shape observation -> audit

`execute` never raises. Observation messages are LLM-facing: short, safe, no internals.
"""

import asyncio
from typing import Any

from pydantic import ValidationError

from support_agent.agent.tools.audit import AuditRecord, AuditSink, Outcome
from support_agent.agent.tools.authz import authorize
from support_agent.agent.tools.base import Risk, max_risk
from support_agent.agent.tools.context import ToolContext
from support_agent.agent.tools.errors import ToolRefusal
from support_agent.agent.tools.ledger import fingerprint
from support_agent.agent.tools.registry import ToolRegistry, ToolSpec
from support_agent.agent.tools.schemas import (
    DeniedObservation,
    ErrorObservation,
    FieldError,
    InvalidObservation,
    Observation,
    OkObservation,
    ToolCallAction,
)
from support_agent.core.logging import get_logger

log = get_logger()

_CACHED_NOTE = "Already retrieved earlier this turn. Use this result instead of calling again."


class ToolGateway:
    def __init__(
        self,
        registry: ToolRegistry,
        audit: AuditSink,
        *,
        read_timeout_seconds: float = 5.0,
        enabled_risks: frozenset[Risk] = frozenset({Risk.READ}),
    ) -> None:
        self._registry = registry
        self._audit = audit
        self._default_timeout = read_timeout_seconds
        # Fail closed: anything not listed here is refused. The write slice widens this.
        self._enabled_risks = enabled_risks

    async def execute(self, action: ToolCallAction, ctx: ToolContext) -> Observation:
        try:
            obs = await self._dispatch(action, ctx)
        except Exception:
            log.exception("tool.gateway_internal_error", tool=action.name)
            obs = ErrorObservation(
                tool=action.name,
                code="GATEWAY_ERROR",
                message="Something went wrong running that tool.",
                retryable=False,
            )

        # A cache hit did no work, so it gets no second audit row.
        if not (isinstance(obs, OkObservation) and obs.cached):
            await self._write_audit(action, ctx, obs)
        return obs

    async def _dispatch(self, action: ToolCallAction, ctx: ToolContext) -> Observation:
        name = action.name

        tool = self._registry.get(name)
        if tool is None:
            return InvalidObservation(
                tool=name,
                code="UNKNOWN_TOOL",
                message=f"No tool named '{name}'. Available: {', '.join(self._registry.names())}.",
            )

        try:
            args = tool.input_model.model_validate(action.arguments)
        except ValidationError as exc:
            return InvalidObservation(
                tool=name,
                code="INVALID_ARGUMENTS",
                message="The arguments do not match the tool's schema. Fix them and call again.",
                errors=[
                    FieldError(
                        field=".".join(str(p) for p in e["loc"]) or "(root)", problem=e["msg"]
                    )
                    for e in exc.errors()
                ],
            )

        fp = fingerprint(name, args.model_dump(mode="json"))
        ctx.ledger.note_call(fp)
        hit = ctx.ledger.cached(fp)
        if hit is not None:
            if isinstance(hit, OkObservation):
                return hit.model_copy(update={"cached": True, "note": _CACHED_NOTE})
            return hit

        obs: Observation
        try:
            authorize(tool, ctx)
            timeout = (
                tool.timeout_seconds if tool.timeout_seconds is not None else self._default_timeout
            )
            async with asyncio.timeout(timeout):
                await tool.precheck(args, ctx)
                self._risk_gate(max_risk(tool.risk, tool.assess_risk(args, ctx)))
                out = await tool.run(args, ctx)
        except ToolRefusal as refusal:
            obs = DeniedObservation(tool=name, code=refusal.code, message=refusal.message)
        except TimeoutError:
            obs = ErrorObservation(
                tool=name,
                code="TOOL_TIMEOUT",
                message="The lookup took too long. You may try once more.",
                retryable=True,
            )
        except Exception:
            log.exception("tool.run_failed", tool=name)
            obs = ErrorObservation(
                tool=name,
                code="TOOL_FAILED",
                message=(
                    "The tool failed unexpectedly."
                    "Do not retry; escalate if the customer still needs help."
                ),
                retryable=False,
            )
        else:
            obs = OkObservation(
                tool=name,
                data=out.model_dump(mode="json", exclude={"truncated"}),
                truncated=out.truncated,
            )

        # Cache deterministic outcomes only. Errors may be transient, so they are re-tried.
        if isinstance(obs, OkObservation | DeniedObservation):
            ctx.ledger.store(fp, obs)
        return obs

    def _risk_gate(self, risk: Risk) -> None:
        """May this call run now? Phase 2 enables READ only and fails closed otherwise.

        The write slice adds: WRITE_HIGH -> NeedsApprovalObservation bound to the
        call fingerprint, and re-validation of state after approval.
        """
        if risk not in self._enabled_risks:
            raise ToolRefusal("ACTION_NOT_AVAILABLE", "This action is not available yet.")

    async def _write_audit(
        self, action: ToolCallAction, ctx: ToolContext, obs: Observation
    ) -> None:
        outcome: Outcome
        if isinstance(obs, OkObservation):
            outcome = "success"
        elif isinstance(obs, ErrorObservation):
            outcome = "error"
        else:
            outcome = "denied"

        raw_order = action.arguments.get("order_id")
        order_id = raw_order if outcome == "success" and isinstance(raw_order, str) else None
        result: dict[str, Any] = {"status": obs.status}
        code = getattr(obs, "code", None)
        if code is not None:
            result["code"] = code

        try:
            await self._audit.record(
                AuditRecord(
                    conversation_id=ctx.conversation_id,
                    customer_id=ctx.ecom_customer_id,
                    tool_name=action.name,
                    args=action.arguments,
                    result=result,
                    outcome=outcome,
                    order_id=order_id,
                )
            )
        except Exception:
            # Best effort for reads. The write slice makes this fail closed.
            log.exception("tool.audit_failed", tool=action.name)

    def specs(self) -> list[ToolSpec]:
        """LLM-ready tool specs. The runtime slice binds these to the model."""
        return self._registry.specs()
