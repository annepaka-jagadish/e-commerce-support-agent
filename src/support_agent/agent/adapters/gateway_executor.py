"""Adapts the real `ToolGateway` to the loop's `ToolExecutor` contract.

Two jobs only: present the gateway's tool specs in the provider's function-calling format, and
return observations as plain JSON dicts. No policy lives here; scoping, validation and audit all
stay in the gateway. Identity never appears in the tool definitions (the tool layer's own
contract test guarantees tools declare no identity fields), and the context passes straight
through to the gateway untouched.
"""

from __future__ import annotations

from typing import Any

from support_agent.agent.contracts.llm import ToolDefinition
from support_agent.agent.tools.context import ToolContext
from support_agent.agent.tools.gateway import ToolGateway
from support_agent.agent.tools.schemas import ToolCallAction


class GatewayExecutor:
    def __init__(self, gateway: ToolGateway) -> None:
        self._gateway = gateway
        self._definitions: list[ToolDefinition] = [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    # Pydantic's schema title is noise for the model.
                    "parameters": {k: v for k, v in spec.input_schema.items() if k != "title"},
                },
            }
            for spec in gateway.specs()
        ]

    def tool_definitions(self) -> list[ToolDefinition]:
        return list(self._definitions)

    async def execute(self, call: ToolCallAction, ctx: ToolContext) -> dict[str, Any]:
        observation = await self._gateway.execute(call, ctx)
        return observation.model_dump(mode="json")
