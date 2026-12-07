"""Tool tests against the real ecom DB, using scenario IDs. Read-only."""

import pytest

pytestmark = [pytest.mark.ecom_db, pytest.mark.usefixtures("_db_pool")]

_MISSING = "ORD-ZZZZZZZZ"  # valid format, does not exist


def _scn(scenarios, key):
    return scenarios["scenarios"][key]


# ---------------------------------------------------------------- list_orders


async def test_list_orders_newest_first(call, scenarios):
    scn = _scn(scenarios, "cancel_ok_pending")
    obs = await call(scn["customer_id"], "list_orders")
    assert obs.status == "ok"
    orders = obs.data["orders"]
    assert len(orders) == 4  # C001 has 4 orders
    assert scn["order_id"] in {o["order_id"] for o in orders}
    placed = [o["placed_at"] for o in orders]
    assert placed == sorted(placed, reverse=True)
    assert obs.data["has_more"] is False


async def test_list_orders_limit_sets_has_more(call, scenarios):
    customer = _scn(scenarios, "cancel_ok_pending")["customer_id"]
    obs = await call(customer, "list_orders", limit=2)
    assert obs.status == "ok"
    assert obs.data["count"] == 2 and obs.data["has_more"] is True
    assert obs.truncated is True


async def test_list_orders_status_filter(call, scenarios):
    customer = _scn(scenarios, "shipped_in_transit")["customer_id"]
    obs = await call(customer, "list_orders", status="shipped")
    assert obs.status == "ok"
    assert {o["status"] for o in obs.data["orders"]} == {"shipped"}
    assert _scn(scenarios, "shipped_in_transit")["order_id"] in {
        o["order_id"] for o in obs.data["orders"]
    }


async def test_list_orders_empty_for_customer_without_orders(call, scenarios):
    customer = scenarios["customer_scenarios"]["no_orders_empty_state"]["customer_id"]
    obs = await call(customer, "list_orders")
    assert obs.status == "ok"
    assert obs.data["orders"] == [] and obs.data["message"] == "No orders found."


# ------------------------------------------------------------ get_order_status


async def test_get_order_status_pending_order(call, scenarios):
    scn = _scn(scenarios, "cancel_ok_pending")
    obs = await call(scn["customer_id"], "get_order_status", order_id=scn["order_id"])
    assert obs.status == "ok"
    data = obs.data
    assert data["status"] == "placed" and data["warehouse_stage"] == "not_started"
    assert data["payment_status"] == "paid"
    assert data["total_paise"] == scn["total_paise"]
    assert {i["product"] for i in data["items"]} == set(scn["items"])
    assert data["shipments"] == []


async def test_get_order_status_with_shipment(call, scenarios):
    scn = _scn(scenarios, "shipped_in_transit")
    obs = await call(scn["customer_id"], "get_order_status", order_id=scn["order_id"])
    assert obs.status == "ok" and obs.data["status"] == "shipped"
    (shipment,) = obs.data["shipments"]
    assert shipment["carrier"] == "Delhivery" and shipment["status"] == "in_transit"
    assert shipment["is_past_eta"] is False


async def test_get_order_status_cancelled(call, scenarios):
    scn = _scn(scenarios, "already_cancelled_refunded")
    obs = await call(scn["customer_id"], "get_order_status", order_id=scn["order_id"])
    assert obs.status == "ok"
    assert obs.data["status"] == "cancelled"
    assert obs.data["payment_status"] == "refunded"
    assert obs.data["cancel_reason"] == "customer_request"


# ------------------------------------------------------------------ ownership


async def test_other_customers_order_is_not_found(call, scenarios):
    mine = _scn(scenarios, "return_outside_window")  # C002
    theirs = _scn(scenarios, "cancel_ok_pending")  # C001
    obs = await call(mine["customer_id"], "get_order_status", order_id=theirs["order_id"])
    assert obs.status == "denied" and obs.code == "ORDER_NOT_FOUND"
    assert theirs["customer_id"] not in obs.model_dump_json()


async def test_nonexistent_and_foreign_orders_are_indistinguishable(call, scenarios):
    mine = _scn(scenarios, "return_outside_window")["customer_id"]
    foreign = await call(
        mine, "get_order_status", order_id=_scn(scenarios, "cancel_ok_pending")["order_id"]
    )
    missing = await call(mine, "get_order_status", order_id=_MISSING)
    assert (foreign.code, foreign.message) == (missing.code, missing.message)


async def test_same_name_customers_are_isolated(call, scenarios):
    c008 = _scn(scenarios, "same_name_c008_order")
    c009 = _scn(scenarios, "same_name_c009_order")
    ok = await call(c008["customer_id"], "get_order_status", order_id=c008["order_id"])
    denied = await call(c009["customer_id"], "get_order_status", order_id=c008["order_id"])
    assert ok.status == "ok"
    assert denied.status == "denied" and denied.code == "ORDER_NOT_FOUND"


async def test_unlinked_account_gets_no_orders_message(call, scenarios):
    order_id = _scn(scenarios, "cancel_ok_pending")["order_id"]
    for name, args in [
        ("list_orders", {}),
        ("get_order_status", {"order_id": order_id}),
        ("track_shipment", {"order_id": order_id}),
    ]:
        obs = await call(None, name, **args)
        assert obs.status == "denied" and obs.code == "NO_LINKED_ACCOUNT"
        assert obs.message == "There are no orders on this account."


async def test_customer_id_argument_is_rejected(call, scenarios):
    scn = _scn(scenarios, "cancel_ok_pending")
    obs = await call(
        scn["customer_id"],
        "get_order_status",
        order_id=scn["order_id"],
        customer_id="CUS-OTHER000",
    )
    assert obs.status == "invalid" and [e.field for e in obs.errors] == ["customer_id"]


async def test_bad_order_id_format_is_invalid(call, scenarios):
    customer = _scn(scenarios, "cancel_ok_pending")["customer_id"]
    obs = await call(customer, "get_order_status", order_id="order 123")
    assert obs.status == "invalid" and obs.code == "INVALID_ARGUMENTS"
    assert "order 123" not in obs.model_dump_json()


# ------------------------------------------------------------- track_shipment


async def test_track_in_transit_has_ordered_events(call, scenarios):
    scn = _scn(scenarios, "shipped_in_transit")
    obs = await call(scn["customer_id"], "track_shipment", order_id=scn["order_id"])
    assert obs.status == "ok" and obs.data["shipped"] is True
    (shipment,) = obs.data["shipments"]
    assert shipment["tracking_number"] and len(shipment["events"]) >= 1
    times = [e["event_time"] for e in shipment["events"]]
    assert times == sorted(times)


async def test_track_exception_shipment_is_past_eta(call, scenarios):
    scn = _scn(scenarios, "shipment_exception")
    obs = await call(scn["customer_id"], "track_shipment", order_id=scn["order_id"])
    assert obs.status == "ok"
    (shipment,) = obs.data["shipments"]
    assert shipment["status"] == "exception" and shipment["is_past_eta"] is True
    assert shipment["events"][-1]["status"] == "exception"


async def test_track_unshipped_order(call, scenarios):
    scn = _scn(scenarios, "cancel_ok_pending")
    obs = await call(scn["customer_id"], "track_shipment", order_id=scn["order_id"])
    assert obs.status == "ok" and obs.data["shipped"] is False
    assert obs.data["shipments"] == []
    assert obs.data["warehouse_stage"] == "not_started"
    assert "not shipped" in obs.data["message"]


async def test_track_delivered_keeps_delivery_note(call, scenarios):
    scn = _scn(scenarios, "delivered_not_received")
    obs = await call(scn["customer_id"], "track_shipment", order_id=scn["order_id"])
    assert obs.status == "ok"
    (shipment,) = obs.data["shipments"]
    assert shipment["status"] == "delivered" and shipment["is_past_eta"] is False
    assert shipment["delivery_note"] == "Left with neighbour/security"


async def test_track_foreign_order_is_not_found(call, scenarios):
    mine = _scn(scenarios, "cancel_ok_pending")["customer_id"]  # C001
    theirs = _scn(scenarios, "shipment_exception")["order_id"]  # C004
    obs = await call(mine, "track_shipment", order_id=theirs)
    assert obs.status == "denied" and obs.code == "ORDER_NOT_FOUND"
