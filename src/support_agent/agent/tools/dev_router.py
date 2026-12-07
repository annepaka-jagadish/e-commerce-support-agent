"""TEMPORARY dev endpoints for exercising the Tool Gateway directly.

Delete this file (and its one include_router line in app/main.py) once /chat exists.

Identity comes only from the JWT via `get_current_user`; the request body can carry
tool arguments and nothing else. The gateway's answer is always HTTP 200 with an
Observation, because denied/invalid/error are normal outcomes for an agent loop.
"""

from functools import lru_cache
from typing import Annotated, Any
from uuid import uuid4

from fastapi import APIRouter, Depends, Header, Path
from pydantic import BaseModel, ConfigDict, Field

from support_agent.agent.tools.audit import EcomDbAuditSink
from support_agent.agent.tools.catalog import build_registry
from support_agent.agent.tools.context import ToolContext
from support_agent.agent.tools.gateway import ToolGateway
from support_agent.agent.tools.ledger import CallLedger
from support_agent.agent.tools.schemas import Observation, ToolCallAction
from support_agent.auth.deps import AuthenticatedUser, get_current_user
from support_agent.core.config import get_settings

router = APIRouter()


class ToolRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolSpecOut(BaseModel):
    name: str
    description: str
    risk: str
    input_schema: dict[str, Any]


@lru_cache
def get_gateway() -> ToolGateway:
    """One gateway per process. Tests replace it with `dependency_overrides`."""
    settings = get_settings()
    return ToolGateway(
        build_registry(),
        EcomDbAuditSink(),
        read_timeout_seconds=settings.tool_timeout_read_seconds,
    )


@router.get("", response_model=list[ToolSpecOut])
async def list_tools(
    _user: Annotated[AuthenticatedUser, Depends(get_current_user)],
    gateway: Annotated[ToolGateway, Depends(get_gateway)],
) -> list[ToolSpecOut]:
    return [
        ToolSpecOut(
            name=s.name,
            description=s.description,
            risk=s.risk.value,
            input_schema=s.input_schema,
        )
        for s in gateway.specs()
    ]


@router.post("/{name}")
async def call_tool(
    name: Annotated[str, Path(min_length=1, max_length=64)],
    body: ToolRequest,
    user: Annotated[AuthenticatedUser, Depends(get_current_user)],
    gateway: Annotated[ToolGateway, Depends(get_gateway)],
    x_conversation_id: Annotated[str | None, Header(max_length=64)] = None,
) -> Observation:
    # Fresh ledger per HTTP request: the per-turn cache is exercised in unit tests,
    # not here. In the real agent, one ledger lives for one turn.
    ctx = ToolContext(
        user_id=user.user_id,
        ecom_customer_id=user.ecom_customer_id,
        conversation_id=x_conversation_id or f"dev-{uuid4().hex[:12]}",
        now=get_settings().simulated_now,
        ledger=CallLedger(),
    )
    return await gateway.execute(ToolCallAction(name=name, arguments=body.arguments), ctx)
