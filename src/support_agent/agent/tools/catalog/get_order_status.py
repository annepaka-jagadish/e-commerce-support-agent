from datetime import datetime

from pydantic import Field

from support_agent.agent.tools.authz import require_customer_id
from support_agent.agent.tools.base import Risk, Tool, ToolInput, ToolOutput
from support_agent.agent.tools.catalog._common import (
    ORDER_ID_PATTERN,
    Model,
    ShipmentOut,
    order_not_found,
    shipment_fields,
)
from support_agent.agent.tools.context import ToolContext
from support_agent.agent.tools.data import orders as orders_data
from support_agent.agent.tools.data import shipments as shipments_data
from support_agent.agent.tools.data.session import read_only_connection
from support_agent.agent.tools.formatting import format_inr, to_ist


class GetOrderStatusIn(ToolInput):
    order_id: str = Field(pattern=ORDER_ID_PATTERN, description="Order ID such as ORD-ABC12345.")


class OrderItemOut(Model):
    item_id: str
    product: str
    size: str | None
    color: str | None
    quantity: int
    unit_price_paise: int
    unit_price_display: str
    item_status: str
    returned_quantity: int


class OrderStatusOut(ToolOutput):
    order_id: str
    status: str
    payment_status: str
    warehouse_stage: str
    placed_at: datetime | None
    delivered_at: datetime | None
    cancelled_at: datetime | None
    cancel_reason: str | None
    items: list[OrderItemOut]
    subtotal_paise: int
    shipping_fee_paise: int
    gst_paise: int
    total_paise: int
    total_display: str
    ship_to_city: str
    ship_to_state: str
    ship_to_pin_code: str
    shipments: list[ShipmentOut]


class GetOrderStatus(Tool[GetOrderStatusIn, OrderStatusOut]):
    name = "get_order_status"
    description = (
        "Get the full status of one of the customer's orders: order and payment status, "
        "warehouse stage, line items, totals, delivery city, and a shipment summary. "
        "Only works for orders on the signed-in customer's account."
    )
    input_model = GetOrderStatusIn
    risk = Risk.READ

    async def run(self, args: GetOrderStatusIn, ctx: ToolContext) -> OrderStatusOut:
        customer_id = require_customer_id(ctx)
        async with read_only_connection() as conn:
            order = await orders_data.get_order(
                conn, order_id=args.order_id, customer_id=customer_id
            )
            if order is None:
                raise order_not_found()
            items = await orders_data.get_order_items(
                conn, order_id=args.order_id, customer_id=customer_id
            )
            shipments = await shipments_data.list_shipments(
                conn, order_id=args.order_id, customer_id=customer_id
            )

        return OrderStatusOut(
            order_id=order["order_id"],
            status=order["status"],
            payment_status=order["payment_status"],
            warehouse_stage=order["warehouse_stage"],
            placed_at=to_ist(order["placed_at"]),
            delivered_at=to_ist(order["delivered_at"]),
            cancelled_at=to_ist(order["cancelled_at"]),
            cancel_reason=order["cancel_reason"],
            items=[
                OrderItemOut(
                    item_id=i["item_id"],
                    product=i["product"],
                    size=i["size"],
                    color=i["color"],
                    quantity=i["quantity"],
                    unit_price_paise=i["unit_price_paise"],
                    unit_price_display=format_inr(i["unit_price_paise"]),
                    item_status=i["item_status"],
                    returned_quantity=i["returned_quantity"],
                )
                for i in items
            ],
            subtotal_paise=order["subtotal_paise"],
            shipping_fee_paise=order["shipping_fee_paise"],
            gst_paise=order["gst_paise"],
            total_paise=order["total_paise"],
            total_display=format_inr(order["total_paise"]),
            ship_to_city=order["city"],
            ship_to_state=order["state"],
            ship_to_pin_code=order["pin_code"],
            shipments=[ShipmentOut(**shipment_fields(s, ctx.now)) for s in shipments],
        )
