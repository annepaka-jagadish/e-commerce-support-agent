"""Agent node: one model call, then exactly one action.

Builds the context, calls the model, parses the result into a single action, and records usage.
A reply ends the turn; a tool call is handed to the tool node; an invalid action adds a short
correction for the model and lets the loop guard decide whether to try again. Provider failures
are not caught here: they propagate and the runtime ends the turn as failed.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from support_agent.agent.actions.parser import parse_action
from support_agent.agent.contracts.actions import CallToolAction, RespondAction
from support_agent.agent.contracts.executor import ToolExecutor
from support_agent.agent.contracts.llm import LLMClient
from support_agent.agent.contracts.messages import Notice
from support_agent.agent.contracts.state import TurnEnv, TurnState
from support_agent.agent.prompts.context_builder import build_messages
from support_agent.agent.prompts.loader import SystemPrompt


def make_agent_node(
    *,
    llm: LLMClient,
    executor: ToolExecutor,
    system_prompt: SystemPrompt,
    window_turns: int,
) -> Callable[[TurnState, TurnEnv], Any]:
    tools = executor.tool_definitions()
    known_tools = frozenset(t["function"]["name"] for t in tools)

    async def agent(state: TurnState, env: TurnEnv) -> dict[str, Any]:
        messages = build_messages(
            system=system_prompt.render(env.today),
            history=env.history,
            user_message=env.user_message,
            items=state["items"],
            window_turns=window_turns,
        )
        result = await llm.complete(messages, tools, deadline=env.deadline)
        action = parse_action(result, known_tools)

        update: dict[str, Any] = {
            "llm_calls": state["llm_calls"] + 1,
            "prompt_tokens": state["prompt_tokens"] + result.usage.prompt_tokens,
            "completion_tokens": state["completion_tokens"] + result.usage.completion_tokens,
            "total_cost": state["total_cost"] + result.usage.cost,
            "pending_call": None,
        }
        if isinstance(action, RespondAction):
            update.update(final_reply=action.text, consecutive_invalid=0)
        elif isinstance(action, CallToolAction):
            update.update(pending_call=action, consecutive_invalid=0)
        else:  # InvalidAction: tell the model what was wrong, count it, let the guard decide
            update.update(
                items=[*state["items"], Notice(action.notice)],
                consecutive_invalid=state["consecutive_invalid"] + 1,
            )
        return update

    return agent
