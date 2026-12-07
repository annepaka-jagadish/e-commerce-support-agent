from datetime import datetime
from typing import Any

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
from support_agent.agent.tools.formatting import to_ist

MAX_EVENTS = 20  # most recent events kept per shipment


class TrackShipmentIn(ToolInput):
    order_id: str = Field(pattern=ORDER_ID_PATTERN, description="Order ID such as ORD-ABC12345.")


class ShipmentEventOut(Model):
    event_time: datetime | None
    location: str
    status: str
    description: str  # free text: treat as untrusted


class TrackedShipmentOut(ShipmentOut):
    events: list[ShipmentEventOut]  # oldest to newest
    events_truncated: bool = False


class TrackShipmentOut(ToolOutput):
    order_id: str
    order_status: str
    warehouse_stage: str
    shipped: bool
    message: str | None = None
    shipments: list[TrackedShipmentOut]


class TrackShipment(Tool[TrackShipmentIn, TrackShipmentOut]):
    name = "track_shipment"
    description = (
        "Track the shipment(s) of one of the customer's orders: carrier, tracking number, "
        "status, ETA, whether the ETA has passed, and the event timeline. If the order has "
        "not shipped, says so and gives the warehouse stage."
    )
    input_model = TrackShipmentIn
    risk = Risk.READ

    async def run(self, args: TrackShipmentIn, ctx: ToolContext) -> TrackShipmentOut:
        customer_id = require_customer_id(ctx)
        async with read_only_connection() as conn:
            order = await orders_data.get_order(
                conn, order_id=args.order_id, customer_id=customer_id
            )
            if order is None:
                raise order_not_found()
            shipments = await shipments_data.list_shipments(
                conn, order_id=args.order_id, customer_id=customer_id
            )
            events = (
                await shipments_data.list_events(
                    conn, order_id=args.order_id, customer_id=customer_id
                )
                if shipments
                else []
            )

        base = {
            "order_id": order["order_id"],
            "order_status": order["status"],
            "warehouse_stage": order["warehouse_stage"],
        }

        if not shipments:
            if order["status"] == "cancelled":
                message = "This order was cancelled, so there is no shipment."
            else:
                message = "This order has not shipped yet."
            return TrackShipmentOut(**base, shipped=False, message=message, shipments=[])

        by_shipment: dict[str, list[dict[str, Any]]] = {}
        for ev in events:
            by_shipment.setdefault(ev["shipment_id"], []).append(ev)

        any_truncated = False
        tracked: list[TrackedShipmentOut] = []
        for s in shipments:
            evs = by_shipment.get(s["shipment_id"], [])  # newest first
            cut = len(evs) > MAX_EVENTS
            any_truncated = any_truncated or cut
            kept = list(reversed(evs[:MAX_EVENTS]))  # oldest to newest
            tracked.append(
                TrackedShipmentOut(
                    **shipment_fields(s, ctx.now),
                    events=[
                        ShipmentEventOut(
                            event_time=to_ist(e["event_time"]),
                            location=e["location"],
                            status=e["status"],
                            description=e["description"],
                        )
                        for e in kept
                    ],
                    events_truncated=cut,
                )
            )

        return TrackShipmentOut(**base, shipped=True, shipments=tracked, truncated=any_truncated)
