# throwaway — not part of the repo
import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

client = AsyncOpenAI(
    api_key=os.environ["AIROUTER_KEY"],  # sk-air-v1-...
    base_url="https://api.airouter.in/v1",
)
MODEL = "openai/gpt-4o-mini"

SIMPLE_SCHEMA = {
    "type": "object",
    "properties": {"x": {"type": "string"}},
    "required": ["x"],
    "additionalProperties": False,
}

# Path A schema: arguments as a JSON string
PATH_A_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {
            "anyOf": [
                {
                    "type": "object",
                    "properties": {
                        "type": {"const": "call_tool"},
                        "tool_name": {"type": "string"},
                        "arguments_json": {"type": "string"},
                    },
                    "required": ["type", "tool_name", "arguments_json"],
                    "additionalProperties": False,
                },
                {
                    "type": "object",
                    "properties": {"type": {"const": "respond"}, "message": {"type": "string"}},
                    "required": ["type", "message"],
                    "additionalProperties": False,
                },
                {
                    "type": "object",
                    "properties": {"type": {"const": "escalate"}, "reason": {"type": "string"}},
                    "required": ["type", "reason"],
                    "additionalProperties": False,
                },
            ]
        }
    },
    "required": ["action"],
    "additionalProperties": False,
}


async def check(name, **kwargs):
    try:
        r = await client.chat.completions.with_raw_response.create(
            model=MODEL, messages=[{"role": "user", "content": "hi"}], **kwargs
        )
        body = r.parse()
        print(f"PASS  {name}")
        print(
            f"      cost_usd={r.headers.get('x-airouter-cost-usd')}  "
            f"req_id={r.headers.get('x-airouter-request-id')}"
        )
        print(f"      usage.total_cost={getattr(body.usage, 'total_cost', 'MISSING')}")
        return body
    except Exception as e:
        print(f"FAIL  {name}: {type(e).__name__}: {e}")
        return None


async def main():
    print("1) model slug + headers + cost field")
    await check("plain call")

    print("2) strict json_schema, trivial object")
    await check(
        "strict simple",
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "simple", "strict": True, "schema": SIMPLE_SCHEMA},
        },
    )

    print("3) strict json_schema, Path A wrapped union")
    b = await check(
        "strict path A",
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "action", "strict": True, "schema": PATH_A_SCHEMA},
        },
    )
    if b:
        print("      content:", b.choices[0].message.content)

    print("4) native tool calling, parallel disabled")
    tools = [
        {
            "type": "function",
            "function": {
                "name": "list_my_orders",
                "description": (
                    "List the customer's orders. Use when the customer asks about their orders."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                    "additionalProperties": False,
                },
                "strict": True,
            },
        }
    ]
    await check("tools", tools=tools, tool_choice="required", parallel_tool_calls=False)


asyncio.run(main())
