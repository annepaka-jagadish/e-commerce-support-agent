"""Shipment queries. Shipments carry no customer_id, so every query joins `orders`."""

from typing import Any

from psycopg import AsyncConnection

Row = dict[str, Any]


async def list_shipments(
    conn: AsyncConnection[Any], *, order_id: str, customer_id: str
) -> list[Row]:
    cur = await conn.execute(
        """
        SELECT s.shipment_id, s.carrier, s.tracking_number, s.status,
               s.shipped_at, s.eta_at, s.delivered_at, s.delivery_note
        FROM shipments s
        JOIN orders o ON o.order_id = s.order_id
        WHERE s.order_id = %(order_id)s AND o.customer_id = %(customer_id)s
        ORDER BY s.shipped_at, s.shipment_id
        """,
        {"order_id": order_id, "customer_id": customer_id},
    )
    return await cur.fetchall()


async def list_events(conn: AsyncConnection[Any], *, order_id: str, customer_id: str) -> list[Row]:
    """All events for the order's shipments, newest first per shipment."""
    cur = await conn.execute(
        """
        SELECT e.shipment_id, e.event_time, e.location, e.status, e.description
        FROM shipment_events e
        JOIN shipments s ON s.shipment_id = e.shipment_id
        JOIN orders o    ON o.order_id = s.order_id
        WHERE s.order_id = %(order_id)s AND o.customer_id = %(customer_id)s
        ORDER BY e.shipment_id, e.event_time DESC
        """,
        {"order_id": order_id, "customer_id": customer_id},
    )
    return await cur.fetchall()
