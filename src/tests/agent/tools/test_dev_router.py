"""Endpoint tests: real JWT auth, real ecom DB (read-only), recording audit sink."""

from collections.abc import Iterator

import pytest

from support_agent.agent.tools.audit import RecordingAuditSink
from support_agent.agent.tools.base import FORBIDDEN_ARG_NAMES
from support_agent.agent.tools.catalog import build_registry
from support_agent.agent.tools.dev_router import get_gateway
from support_agent.agent.tools.gateway import ToolGateway
from support_agent.app.main import app

pytestmark = [pytest.mark.ecom_db, pytest.mark.usefixtures("_db_pool")]


@pytest.fixture
def sink() -> Iterator[RecordingAuditSink]:
    # Never write audit rows to the live ecom DB from tests.
    recording = RecordingAuditSink()
    gateway = ToolGateway(build_registry(), recording)
    app.dependency_overrides[get_gateway] = lambda: gateway
    yield recording
    app.dependency_overrides.pop(get_gateway, None)


def _scn(scenarios, key):
    return scenarios["scenarios"][key]


async def _login_ecom(client, email: str) -> dict[str, str]:
    r = await client.post("/auth/login", json={"email": email})
    assert r.status_code == 200 and r.json()["status"] == "authenticated"
    return {"Authorization": f"Bearer {r.json()['token']}"}


async def _register_unlinked(client) -> dict[str, str]:
    r = await client.post(
        "/auth/register",
        json={"email": "tools.unlinked@example.com", "password": "correct-horse-1"},
    )
    assert r.status_code == 201
    return {"Authorization": f"Bearer {r.json()['token']}"}


async def test_endpoints_require_authentication(client, sink):
    assert (await client.get("/tools")).status_code == 401
    assert (await client.post("/tools/list_orders", json={})).status_code == 401


async def test_list_tools_exposes_specs_without_identity_fields(client, scenarios, sink):
    scn = _scn(scenarios, "cancel_ok_pending")
    headers = await _login_ecom(client, scn["customer_email"])
    r = await client.get("/tools", headers=headers)
    assert r.status_code == 200
    specs = r.json()
    assert [s["name"] for s in specs] == ["get_order_status", "list_orders", "track_shipment"]
    for spec in specs:
        assert not FORBIDDEN_ARG_NAMES & set(spec["input_schema"].get("properties", {}))


async def test_list_orders_uses_identity_from_the_token(client, scenarios, sink):
    scn = _scn(scenarios, "cancel_ok_pending")
    headers = await _login_ecom(client, scn["customer_email"])
    r = await client.post("/tools/list_orders", json={}, headers=headers)
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and len(body["data"]["orders"]) == 4
    (rec,) = sink.records
    assert rec.customer_id == scn["customer_id"] and rec.outcome == "success"


async def test_foreign_order_is_denied_as_not_found(client, scenarios, sink):
    mine = _scn(scenarios, "return_outside_window")  # C002
    theirs = _scn(scenarios, "cancel_ok_pending")  # C001
    headers = await _login_ecom(client, mine["customer_email"])
    r = await client.post(
        "/tools/get_order_status",
        json={"arguments": {"order_id": theirs["order_id"]}},
        headers=headers,
    )
    assert r.status_code == 200
    assert r.json()["status"] == "denied" and r.json()["code"] == "ORDER_NOT_FOUND"
    assert sink.records[0].outcome == "denied" and sink.records[0].order_id is None


async def test_customer_id_inside_arguments_is_invalid(client, scenarios, sink):
    scn = _scn(scenarios, "cancel_ok_pending")
    headers = await _login_ecom(client, scn["customer_email"])
    r = await client.post(
        "/tools/get_order_status",
        json={"arguments": {"order_id": scn["order_id"], "customer_id": "CUS-OTHER000"}},
        headers=headers,
    )
    body = r.json()
    assert r.status_code == 200 and body["status"] == "invalid"
    assert [e["field"] for e in body["errors"]] == ["customer_id"]


async def test_customer_id_at_top_level_is_rejected_by_the_request_model(client, scenarios, sink):
    scn = _scn(scenarios, "cancel_ok_pending")
    headers = await _login_ecom(client, scn["customer_email"])
    r = await client.post(
        "/tools/list_orders",
        json={"arguments": {}, "customer_id": "CUS-OTHER000"},
        headers=headers,
    )
    assert r.status_code == 422
    assert sink.records == []


async def test_unlinked_user_gets_no_orders_message(client, sink):
    headers = await _register_unlinked(client)
    r = await client.post("/tools/list_orders", json={}, headers=headers)
    body = r.json()
    assert body["status"] == "denied" and body["code"] == "NO_LINKED_ACCOUNT"
    assert body["message"] == "There are no orders on this account."


async def test_unknown_tool_is_invalid(client, scenarios, sink):
    scn = _scn(scenarios, "cancel_ok_pending")
    headers = await _login_ecom(client, scn["customer_email"])
    r = await client.post("/tools/does_not_exist", json={}, headers=headers)
    assert r.status_code == 200
    assert r.json()["status"] == "invalid" and r.json()["code"] == "UNKNOWN_TOOL"
