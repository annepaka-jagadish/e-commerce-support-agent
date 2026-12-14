"""Graph builder: retrieve node is optional and wired when provided."""

from __future__ import annotations

from typing import Any

from support_agent.agent.graph.builder import build_graph
from support_agent.agent.graph.routing import RETRIEVE


def _noop_node():
    async def node(state: Any, env: Any) -> dict[str, Any]:
        return {}

    return node


def test_build_graph_without_retrieve() -> None:
    g = build_graph(
        loop_guard=_noop_node(),
        agent=_noop_node(),
        tool_executor=_noop_node(),
        fallback=_noop_node(),
    )
    nodes = g._compiled.get_graph().nodes  # type: ignore[attr-defined]
    assert RETRIEVE not in nodes


def test_build_graph_with_retrieve() -> None:
    g = build_graph(
        loop_guard=_noop_node(),
        agent=_noop_node(),
        tool_executor=_noop_node(),
        fallback=_noop_node(),
        retrieve=_noop_node(),
    )
    nodes = g._compiled.get_graph().nodes  # type: ignore[attr-defined]
    assert RETRIEVE in nodes
