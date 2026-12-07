"""Order queries. Every function requires `customer_id` and puts it in the WHERE clause.

Deliberately plain SQL, no repository abstraction: the ownership filter must stay
visible in code review. A not-owned order is simply "not found".
"""

from typing import Any

from psycopg import AsyncConnection

Row = dict[str, Any]


async def list_orders(
    conn: AsyncConnection[Any], *, customer_id: str, status: str | None, limit: int
) -> list[Row]:
    """Newest first, deterministic. Callers pass limit+1 to detect `has_more`."""
    cur = await conn.execute(
        """
        SELECT o.order_id, o.status, o.payment_status, o.total_paise, o.placed_at,
               COALESCE(array_agg(p.name ORDER BY p.name)
                        FILTER (WHERE p.name IS NOT NULL), '{}') AS item_names
        FROM orders o
        LEFT JOIN order_items oi      ON oi.order_id = o.order_id
        LEFT JOIN product_variants v  ON v.variant_id = oi.variant_id
        LEFT JOIN products p          ON p.product_id = v.product_id
        WHERE o.customer_id = %(customer_id)s
          AND (%(status)s::text IS NULL OR o.status = %(status)s::text)
        GROUP BY o.order_id
        ORDER BY o.placed_at DESC, o.order_id
        LIMIT %(limit)s
        """,
        {"customer_id": customer_id, "status": status, "limit": limit},
    )
    return await cur.fetchall()


async def get_order(conn: AsyncConnection[Any], *, order_id: str, customer_id: str) -> Row | None:
    cur = await conn.execute(
        """
        SELECT o.order_id, o.status, o.payment_status, o.warehouse_stage,
               o.subtotal_paise, o.shipping_fee_paise, o.gst_paise, o.total_paise,
               o.placed_at, o.delivered_at, o.cancelled_at, o.cancel_reason,
               a.city, a.state, a.pin_code
        FROM orders o
        JOIN addresses a ON a.address_id = o.shipping_address_id
                        AND a.customer_id = o.customer_id
        WHERE o.order_id = %(order_id)s AND o.customer_id = %(customer_id)s
        """,
        {"order_id": order_id, "customer_id": customer_id},
    )
    return await cur.fetchone()


async def get_order_items(
    conn: AsyncConnection[Any], *, order_id: str, customer_id: str
) -> list[Row]:
    # order_items has no customer_id, so ownership is enforced by joining orders.
    cur = await conn.execute(
        """
        SELECT oi.item_id, p.name AS product, v.size, v.color, oi.quantity,
               oi.unit_price_paise, oi.item_status, oi.returned_quantity
        FROM order_items oi
        JOIN orders o           ON o.order_id = oi.order_id
        JOIN product_variants v ON v.variant_id = oi.variant_id
        JOIN products p         ON p.product_id = v.product_id
        WHERE oi.order_id = %(order_id)s AND o.customer_id = %(customer_id)s
        ORDER BY oi.item_id
        """,
        {"order_id": order_id, "customer_id": customer_id},
    )
    return await cur.fetchall()
