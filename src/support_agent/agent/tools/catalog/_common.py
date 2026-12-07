"""Shared pieces for catalog tools."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict

from support_agent.agent.tools.errors import ToolRefusal
from support_agent.agent.tools.formatting import to_ist

ORDER_ID_PATTERN = r"^ORD-[0-9A-Z]{6,8}$"


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


def order_not_found() -> ToolRefusal:
    """One answer for 'does not exist' and 'belongs to someone else' (no enumeration)."""
    return ToolRefusal("ORDER_NOT_FOUND", "No order with that ID was found on this account.")


class ShipmentOut(Model):
    shipment_id: str
    carrier: str
    tracking_number: str
    status: str
    shipped_at: datetime | None
    eta_at: datetime | None
    delivered_at: datetime | None
    is_past_eta: bool
    delivery_note: str | None  # free text from the carrier: treat as untrusted


def shipment_fields(row: dict[str, Any], now: datetime) -> dict[str, Any]:
    eta = row["eta_at"]
    return {
        "shipment_id": row["shipment_id"],
        "carrier": row["carrier"],
        "tracking_number": row["tracking_number"],
        "status": row["status"],
        "shipped_at": to_ist(row["shipped_at"]),
        "eta_at": to_ist(eta),
        "delivered_at": to_ist(row["delivered_at"]),
        "is_past_eta": eta is not None and row["status"] != "delivered" and eta < now,
        "delivery_note": row["delivery_note"],
    }
