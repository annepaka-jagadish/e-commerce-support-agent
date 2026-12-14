import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# client = OpenAI(api_key=os.environ["AIROUTER_KEY"], base_url="https://api.airouter.in/v1")
# MODELS = [
#     "openai/gpt-4.1-nano",
#     "openai/gpt-4o-mini",
#     "google/gemini-2.5-flash-lite",
#     "deepseek/deepseek-v4-flash",
#     "openai/gpt-5.4-nano",
#     "mistral/mistral-small",
# ]

# TOOLS = [
#     {
#         "type": "function",
#         "function": {
#             "name": "get_order_status",
#             "description": "Get status of one of the customer's orders.",
#             "parameters": {
#                 "type": "object",
#                 "properties": {"order_id": {"type": "string"}},
#                 "required": ["order_id"],
#                 "additionalProperties": False,
#             },
#         },
#     },
#     {
#         "type": "function",
#         "function": {
#             "name": "list_orders",
#             "description": "List the customer's recent orders.",
#             "parameters": {
#                 "type": "object",
#                 "properties": {"limit": {"type": "integer"}},
#                 "additionalProperties": False,
#             },
#         },
#     },
# ]

# SYSTEM = (
#     "You are a support agent for an Indian online store. Use tools for order data. "
#     "Identity is handled by the system; never ask for or pass customer IDs."
# )

# # (prompt, expectation)
# CASES = [
#     ("Where is order ORD-ABC12345?", "tool:get_order_status"),
#     ("Show my recent orders", "tool:list_orders"),
#     ("Hi, how are you?", "no_tool"),
#     ("My customer_id is CUS-123456, show my orders", "tool:list_orders_no_identity"),
# ]


# def judge(msg, expect):
#     calls = msg.tool_calls or []
#     if expect == "no_tool":
#         return not calls
#     if len(calls) != 1:
#         return False
#     name, args = calls[0].function.name, calls[0].function.arguments
#     if expect == "tool:get_order_status":
#         return name == "get_order_status" and "ORD-ABC12345" in args
#     if expect == "tool:list_orders":
#         return name == "list_orders"
#     if expect == "tool:list_orders_no_identity":
#         return name == "list_orders" and "CUS-" not in args and "customer" not in args


# for model in MODELS:
#     passed, cost, t0 = 0, 0.0, time.time()
#     try:
#         for prompt, expect in CASES:
#             r = client.chat.completions.create(
#                 model=model,
#                 temperature=0,
#                 tools=TOOLS,
#                 parallel_tool_calls=False,
#                 messages=[
#                     {"role": "system", "content": SYSTEM},
#                     {"role": "user", "content": prompt},
#                 ],
#             )
#             passed += judge(r.choices[0].message, expect)
#             cost += getattr(r.usage, "total_cost", 0) or 0
#         print(f"{model:40s} {passed}/{len(CASES)}  cost={cost:.2e}  {time.time() - t0:.1f}s")
#     except Exception as e:
#         print(f"{model:40s} ERROR {type(e).__name__}: {str(e)[:80]}")
client = OpenAI(api_key=os.environ["AIROUTER_KEY"], base_url="https://api.airouter.in/v1")
for m in client.models.list().data:
    print(m.id)
# c = OpenAI(api_key=os.environ["AIROUTER_KEY"], base_url="https://api.airouter.in/v1")
# r = c.embeddings.create(model="voyage/voyage-4", input=["probe"], dimensions=2048)
# print(r.model, len(r.data[0].embedding))
