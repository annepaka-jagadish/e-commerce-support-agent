"""What the loop needs from the tool layer. The real gateway is adapted to this in `bootstrap`."""

from __future__ import annotations

from typing import Any, Protocol

from support_agent.agent.contracts.llm import ToolDefinition
from support_agent.agent.tools.context import ToolContext
from support_agent.agent.tools.schemas import ToolCallAction


class ToolExecutor(Protocol):
    def tool_definitions(self) -> list[ToolDefinition]:
        """Tools in the provider's function-calling format. Never include identity fields."""
        ...

    async def execute(self, call: ToolCallAction, ctx: ToolContext) -> dict[str, Any]:
        """Run one call. Returns a JSON-safe observation dict that always has a "status" key.

        Must not raise for business outcomes (denied, invalid, not found, timeout).
        """
        ...
