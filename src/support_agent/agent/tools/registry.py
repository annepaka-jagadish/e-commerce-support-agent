"""Tool registry: explicit registration, contract enforcement, LLM-ready specs."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from support_agent.agent.tools.base import Risk, Tool, validate_tool_class
from support_agent.agent.tools.errors import ToolContractError

AnyTool = Tool[Any, Any]


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """What the runtime hands to the LLM for tool binding."""

    name: str
    description: str
    input_schema: dict[str, Any]
    risk: Risk


class ToolRegistry:
    def __init__(self, tools: Iterable[AnyTool] = ()) -> None:
        self._tools: dict[str, AnyTool] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: AnyTool) -> None:
        validate_tool_class(type(tool))  # raises ToolContractError
        if tool.name in self._tools:
            raise ToolContractError(f"duplicate tool name: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> AnyTool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def specs(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name=t.name,
                description=t.description,
                input_schema=t.input_model.model_json_schema(),
                risk=t.risk,
            )
            for t in (self._tools[n] for n in self.names())
        ]

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: object) -> bool:
        return name in self._tools
