"""End-to-end smoke test for the dev tool endpoints, via httpx against a running server.

    uv run python scripts/dev.py            # terminal 1
    uv run python scripts/smoke_tools.py    # terminal 2

Needs scenarios.json (repo root, or set SCENARIOS_FILE). NOTE: this hits the real
gateway with the real audit sink, so it writes rows to the ecom `support_actions_log`.
"""

import json
import os
import sys
from pathlib import Path
from typing import Any

import httpx

BASE = os.environ.get("API_BASE", "http://localhost:8000")
SMOKE_EMAIL = "smoke.tools@example.com"
SMOKE_PASSWORD = "smoke-password-1"

_failures = 0


def check(label: str, ok: bool, detail: str = "") -> None:
    global _failures
    if not ok:
        _failures += 1
    print(f"{'PASS' if ok else 'FAIL'}  {label}" + (f"  [{detail}]" if detail and not ok else ""))


def load_scenarios() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[1]
    path = Path(os.environ.get("SCENARIOS_FILE") or root / "scenarios.json")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def call(client: httpx.Client, headers: dict[str, str], name: str, **arguments: Any) -> dict:
    r = client.post(f"/tools/{name}", json={"arguments": arguments}, headers=headers)
    assert r.status_code == 200, f"{name}: HTTP {r.status_code} {r.text}"
    return r.json()


def main() -> int:
    scn = load_scenarios()["scenarios"]
    mine = scn["cancel_ok_pending"]  # C001
    transit = scn["shipped_in_transit"]  # C001
    foreign = scn["return_outside_window"]  # C002

    with httpx.Client(base_url=BASE, timeout=15) as client:
        r = client.post("/auth/login", json={"email": mine["customer_email"]})
        check("login as C001", r.status_code == 200 and r.json().get("status") == "authenticated")
        auth = bearer(r.json()["token"])

        check("no token -> 401", client.post("/tools/list_orders", json={}).status_code == 401)

        r = client.get("/tools", headers=auth)
        names = [s["name"] for s in r.json()] if r.status_code == 200 else []
        check(
            "GET /tools lists the 3 read tools",
            names == ["get_order_status", "list_orders", "track_shipment"],
            str(names),
        )

        obs = call(client, auth, "list_orders")
        check("list_orders ok, 4 orders", obs["status"] == "ok" and len(obs["data"]["orders"]) == 4)

        obs = call(client, auth, "get_order_status", order_id=mine["order_id"])
        check(
            "get_order_status ok (placed)",
            obs["status"] == "ok" and obs["data"]["status"] == "placed",
        )

        obs = call(client, auth, "track_shipment", order_id=transit["order_id"])
        ship = obs["data"]["shipments"][0] if obs["status"] == "ok" else {}
        check(
            "track_shipment ok (in_transit, Delhivery)",
            ship.get("status") == "in_transit" and ship.get("carrier") == "Delhivery",
        )

        obs = call(client, auth, "get_order_status", order_id=foreign["order_id"])
        check(
            "other customer's order -> denied ORDER_NOT_FOUND",
            obs["status"] == "denied" and obs["code"] == "ORDER_NOT_FOUND",
        )

        obs = call(
            client, auth, "get_order_status", order_id=mine["order_id"], customer_id="CUS-OTHER000"
        )
        check("customer_id argument -> invalid", obs["status"] == "invalid")

        obs = call(client, auth, "no_such_tool")
        check(
            "unknown tool -> invalid", obs["status"] == "invalid" and obs["code"] == "UNKNOWN_TOOL"
        )

        # Account with no ecom link: register, or log in if it already exists.
        r = client.post("/auth/register", json={"email": SMOKE_EMAIL, "password": SMOKE_PASSWORD})
        if r.status_code == 409:
            r = client.post(
                "/auth/login-password", json={"email": SMOKE_EMAIL, "password": SMOKE_PASSWORD}
            )
        check("unlinked user obtains a token", r.status_code in (200, 201), r.text)
        unlinked = bearer(r.json()["token"])

        obs = call(client, unlinked, "list_orders")
        check(
            "unlinked user -> 'no orders on this account'",
            obs["status"] == "denied"
            and obs["code"] == "NO_LINKED_ACCOUNT"
            and obs["message"] == "There are no orders on this account.",
        )

    print("\nALL PASS" if _failures == 0 else f"\n{_failures} CHECK(S) FAILED")
    return 1 if _failures else 0


if __name__ == "__main__":
    sys.exit(main())
