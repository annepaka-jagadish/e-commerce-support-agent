"""Assembles the agent from settings. The only place concrete pieces are chosen and connected.

Everything else receives its collaborators as arguments, so tests build their own wiring (a fake
model, a fake executor) through the same function.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from support_agent.agent.adapters.gateway_executor import GatewayExecutor
from support_agent.agent.contracts.executor import ToolExecutor
from support_agent.agent.contracts.halt import HaltReason
from support_agent.agent.contracts.llm import LLMClient, LLMUnavailable
from support_agent.agent.graph.builder import build_graph
from support_agent.agent.guards.fallback_replies import fallback_reply
from support_agent.agent.guards.limits import TurnLimits
from support_agent.agent.llm.openai_client import OpenAIClient
from support_agent.agent.memory.checkpointer import Checkpointer
from support_agent.agent.nodes.agent import make_agent_node
from support_agent.agent.nodes.fallback import fallback
from support_agent.agent.nodes.loop_guard import make_loop_guard_node
from support_agent.agent.nodes.retrieve import make_retrieve_node
from support_agent.agent.nodes.tool_executor import make_tool_executor_node
from support_agent.agent.prompts.loader import SystemPrompt, load_system_prompt
from support_agent.agent.retrieval.action import RETRIEVE_TOOL_NAME
from support_agent.agent.retrieval.bootstrap import build_retriever
from support_agent.agent.retrieval.types import Retriever
from support_agent.agent.runtime.agent_runtime import AgentRuntime
from support_agent.agent.services.chat_service import ChatService
from support_agent.agent.tools.audit import EcomDbAuditSink
from support_agent.agent.tools.catalog import build_registry
from support_agent.agent.tools.gateway import ToolGateway
from support_agent.core.config import Settings
from support_agent.core.logging import get_logger

# Graph steps per model call: loop guard, agent, tool. Plus the fallback and some headroom.
_STEPS_PER_MODEL_CALL = 3
_RECURSION_HEADROOM = 5

log = get_logger()


def recursion_limit(limits: TurnLimits) -> int:
    return limits.max_steps * _STEPS_PER_MODEL_CALL + _RECURSION_HEADROOM


@dataclass(frozen=True, slots=True)
class AgentStack:
    """What the service layer needs: the runtime plus the values it records on each turn."""

    runtime: AgentRuntime
    model: str
    prompt_version: str
    history_window_turns: int
    stale_after_seconds: float  # a running turn older than this is treated as crashed


def build_runtime(
    settings: Settings,
    *,
    executor: ToolExecutor,
    retriever: Retriever | None = None,
    llm: LLMClient | None = None,
    system_prompt: SystemPrompt | None = None,
    checkpointer: Any | None = None,
) -> AgentStack:
    limits = TurnLimits.from_settings(settings)
    prompt = system_prompt or load_system_prompt()
    model_client = llm or OpenAIClient.from_settings(settings)

    graph = build_graph(
        loop_guard=make_loop_guard_node(limits=limits),
        agent=make_agent_node(
            llm=model_client,
            executor=executor,
            system_prompt=prompt,
            window_turns=settings.history_window_turns,
            retrieval_tool_name=RETRIEVE_TOOL_NAME if retriever is not None else None,
        ),
        tool_executor=make_tool_executor_node(executor=executor, limits=limits),
        retrieve=(
            make_retrieve_node(retriever=retriever, limits=limits)
            if retriever is not None
            else None
        ),
        fallback=fallback,
        checkpointer=checkpointer,
    )
    runtime = AgentRuntime(
        graph=graph,
        turn_timeout_seconds=limits.turn_timeout_seconds,
        timeout_reply=fallback_reply(HaltReason.TIMEOUT),
        recursion_limit=recursion_limit(limits),
    )
    return AgentStack(
        runtime=runtime,
        model=settings.llm_model,
        prompt_version=prompt.version,
        history_window_turns=settings.history_window_turns,
        stale_after_seconds=limits.turn_timeout_seconds + settings.agent_stale_turn_margin_seconds,
    )


def build_gateway(settings: Settings) -> ToolGateway:
    return ToolGateway(
        build_registry(),
        EcomDbAuditSink(),
        read_timeout_seconds=settings.tool_timeout_read_seconds,
    )


def build_chat_service(
    settings: Settings, stack: AgentStack, checkpoints: Checkpointer | None = None
) -> ChatService:
    return ChatService(
        runtime=stack.runtime,
        model=stack.model,
        prompt_version=stack.prompt_version,
        history_window_turns=stack.history_window_turns,
        stale_after_seconds=stack.stale_after_seconds,
        simulated_now=settings.simulated_now,
        checkpoints=checkpoints,
    )


@dataclass(frozen=True, slots=True)
class AgentApp:
    """The running agent: what the app keeps for its lifetime and must close at shutdown."""

    chat_service: ChatService
    checkpointer: Checkpointer

    async def close(self) -> None:
        await self.checkpointer.close()


async def start_agent(settings: Settings) -> AgentApp:
    """Start everything the chat route needs.

    A bad key or an unknown model stops startup with a clear error. An unreachable provider only
    logs a warning: the per-call retries handle a slow or briefly unavailable model.
    """
    llm = OpenAIClient.from_settings(settings)
    try:
        await llm.verify()
    except LLMUnavailable:
        log.warning("llm.verify_unreachable", model=settings.llm_model)

    checkpointer = await Checkpointer.open(settings.agent_db_url)
    try:
        await checkpointer.setup()
        stack = build_runtime(
            settings,
            executor=GatewayExecutor(build_gateway(settings)),
            retriever=build_retriever(settings),
            llm=llm,
            checkpointer=checkpointer.saver,
        )
    except BaseException:
        await checkpointer.close()
        raise
    return AgentApp(
        chat_service=build_chat_service(settings, stack, checkpointer),
        checkpointer=checkpointer,
    )
