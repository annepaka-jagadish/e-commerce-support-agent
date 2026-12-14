"""Wires the nodes into the turn graph. Wiring only: no decisions live here.

The turn environment (user message, history, tool context, deadlines) is passed in the run
config, never in state, so nothing identity-related can be checkpointed. `TurnGraph` is the only
object other packages see; it hides the framework.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable, Hashable
from typing import Any, Protocol

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from support_agent.agent.contracts.state import TurnEnv, TurnState, initial_state
from support_agent.agent.graph import routing

ENV_KEY = "turn_env"

NodeFn = Callable[[TurnState, TurnEnv], Awaitable[dict[str, Any]]]


class _ConfiguredNode(Protocol):
    """The node shape LangGraph accepts when a node wants the run config (names matter)."""

    async def __call__(self, state: TurnState, config: RunnableConfig) -> dict[str, Any]: ...


def _with_env(node: NodeFn) -> _ConfiguredNode:
    async def run(state: TurnState, config: RunnableConfig) -> dict[str, Any]:
        env = config["configurable"][ENV_KEY]
        return await node(state, env)

    return run


class TurnGraph:
    def __init__(self, compiled: Any) -> None:
        self._compiled = compiled

    async def states(
        self, env: TurnEnv, *, thread_id: str, recursion_limit: int
    ) -> AsyncIterator[TurnState]:
        """Yield the full state after each step. The last item is the final state."""
        config: RunnableConfig = {
            "configurable": {"thread_id": thread_id, ENV_KEY: env},
            "recursion_limit": recursion_limit,
        }
        async for snapshot in self._compiled.astream(initial_state(), config, stream_mode="values"):
            yield snapshot


def build_graph(
    *,
    loop_guard: NodeFn,
    agent: NodeFn,
    tool_executor: NodeFn,
    fallback: NodeFn,
    retrieve: NodeFn | None = None,
    checkpointer: Any | None = None,
) -> TurnGraph:
    graph = StateGraph(TurnState)
    graph.add_node(routing.LOOP_GUARD, _with_env(loop_guard))
    graph.add_node(routing.AGENT, _with_env(agent))
    graph.add_node(routing.TOOL_EXECUTOR, _with_env(tool_executor))
    graph.add_node(routing.FALLBACK, _with_env(fallback))

    graph.add_edge(START, routing.LOOP_GUARD)
    graph.add_conditional_edges(
        routing.LOOP_GUARD,
        routing.after_guard,
        {routing.FALLBACK: routing.FALLBACK, routing.AGENT: routing.AGENT},
    )

    agent_targets: dict[Hashable, str] = {
        routing.DONE: END,
        routing.TOOL_EXECUTOR: routing.TOOL_EXECUTOR,
        routing.LOOP_GUARD: routing.LOOP_GUARD,
    }
    if retrieve is not None:
        graph.add_node(routing.RETRIEVE, _with_env(retrieve))
        agent_targets[routing.RETRIEVE] = routing.RETRIEVE
        graph.add_conditional_edges(
            routing.RETRIEVE,
            routing.after_retrieve,
            {routing.FALLBACK: routing.FALLBACK, routing.LOOP_GUARD: routing.LOOP_GUARD},
        )

    graph.add_conditional_edges(routing.AGENT, routing.after_agent, agent_targets)
    graph.add_conditional_edges(
        routing.TOOL_EXECUTOR,
        routing.after_tool,
        {routing.FALLBACK: routing.FALLBACK, routing.LOOP_GUARD: routing.LOOP_GUARD},
    )
    graph.add_edge(routing.FALLBACK, END)
    return TurnGraph(graph.compile(checkpointer=checkpointer))
