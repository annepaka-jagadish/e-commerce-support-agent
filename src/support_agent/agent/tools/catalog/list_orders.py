from datetime import datetime
from typing import Literal

from pydantic import Field

from support_agent.agent.tools.authz import require_customer_id
from support_agent.agent.tools.base import Risk, Tool, ToolInput, ToolOutput
from support_agent.agent.tools.catalog._common import Model
from support_agent.agent.tools.context import ToolContext
from support_agent.agent.tools.data import orders as orders_data
from support_agent.agent.tools.data.session import read_only_connection
from support_agent.agent.tools.formatting import format_inr, to_ist

OrderStatus = Literal["placed", "processing", "shipped", "delivered", "cancelled"]


class ListOrdersIn(ToolInput):
    status: OrderStatus | None = Field(default=None, description="Only orders with this status.")
    limit: int = Field(default=10, ge=1, le=20, description="Maximum orders to return.")


class OrderSummary(Model):
    order_id: str
    status: str
    payment_status: str
    total_paise: int
    total_display: str
    placed_at: datetime | None
    item_names: list[str]


class ListOrdersOut(ToolOutput):
    orders: list[OrderSummary]
    count: int
    has_more: bool
    message: str | None = None


class ListOrders(Tool[ListOrdersIn, ListOrdersOut]):
    name = "list_orders"
    description = (
        "List the signed-in customer's orders, newest first, with status, total and item names. "
        "Use it when the customer has not given an order ID or asks about their orders in general."
    )
    input_model = ListOrdersIn
    risk = Risk.READ

    async def run(self, args: ListOrdersIn, ctx: ToolContext) -> ListOrdersOut:
        customer_id = require_customer_id(ctx)
        async with read_only_connection() as conn:
            rows = await orders_data.list_orders(
                conn, customer_id=customer_id, status=args.status, limit=args.limit + 1
            )
        has_more = len(rows) > args.limit
        orders = [
            OrderSummary(
                order_id=r["order_id"],
                status=r["status"],
                payment_status=r["payment_status"],
                total_paise=r["total_paise"],
                total_display=format_inr(r["total_paise"]),
                placed_at=to_ist(r["placed_at"]),
                item_names=list(r["item_names"]),
            )
            for r in rows[: args.limit]
        ]
        return ListOrdersOut(
            orders=orders,
            count=len(orders),
            has_more=has_more,
            message=None if orders else "No orders found.",
            truncated=has_more,
        )
