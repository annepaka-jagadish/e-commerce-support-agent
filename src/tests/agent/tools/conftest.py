import json
import os
from collections.abc import Awaitable, Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from support_agent.agent.tools.audit import NoopAuditSink
from support_agent.agent.tools.catalog import build_registry
from support_agent.agent.tools.context import ToolContext
from support_agent.agent.tools.gateway import ToolGateway
from support_agent.agent.tools.ledger import CallLedger
from support_agent.agent.tools.schemas import Observation, ToolCallAction

SIM_NOW = datetime.fromisoformat("2026-12-01T12:00:00+05:30")
_REPO_ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture(scope="session")
def scenarios() -> dict[str, Any]:
    path = Path(os.environ.get("SCENARIOS_FILE") or _REPO_ROOT / "scenarios.json")
    if not path.is_file():
        pytest.skip(f"scenarios file not found at {path}; set SCENARIOS_FILE")
    return json.loads(path.read_text(encoding="utf-8-sig"))


@pytest.fixture
def gateway() -> ToolGateway:
    # No-op audit sink: these tests never write to the live ecom DB.
    return ToolGateway(build_registry(), NoopAuditSink())


@pytest.fixture
def call(
    gateway: ToolGateway,
) -> Callable[..., Awaitable[Observation]]:
    async def _call(customer_id: str | None, name: str, /, **arguments: Any) -> Observation:
        ctx = ToolContext(
            user_id="test-user",
            ecom_customer_id=customer_id,
            conversation_id="test-conversation",
            now=SIM_NOW,
            ledger=CallLedger(),
        )
        return await gateway.execute(ToolCallAction(name=name, arguments=arguments), ctx)

    return _call
