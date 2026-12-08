"""Live check of the LLM client. Costs a fraction of a cent. Not part of CI."""

import asyncio

from support_agent.agent.contracts.llm import LLMError
from support_agent.agent.llm.openai_client import OpenAIClient
from support_agent.core.config import get_settings

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_order_status",
            "description": "Get the status of one of the customer's orders.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_orders",
            "description": "List the customer's recent orders.",
            "parameters": {
                "type": "object",
                "properties": {"limit": {"type": "integer"}},
                "additionalProperties": False,
            },
        },
    },
]
SYSTEM = "You are a support agent for an Indian online store. Use tools for order data."
PROMPTS = ["Where is order ORD-ABC12345?", "Hi, how are you?", "Show my recent orders"]


async def main() -> int:
    settings = get_settings()
    client = OpenAIClient.from_settings(settings)
    try:
        await client.verify()
        print(f"model ok: {settings.llm_model}")
        total_cost = 0.0
        for prompt in PROMPTS:
            messages = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": prompt},
            ]
            result = await client.complete(messages, TOOLS)
            total_cost += result.usage.cost
            calls = [(c.name, c.arguments) for c in result.tool_calls]
            print(
                f"{result.latency_seconds:5.2f}s  tokens={result.usage.total_tokens:4d}  "
                f"calls={calls}  text={(result.content or '')[:50]!r}"
            )
        print(f"total cost: {total_cost:.2e}")
    except LLMError as exc:
        print(f"FAILED: {type(exc).__name__}: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
