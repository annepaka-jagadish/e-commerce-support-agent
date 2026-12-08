"""End-to-end smoke test of POST /chat against a running server and the real model.

    uv run python scripts/dev.py                       # terminal 1
    uv run python scripts/smoke_chat.py [ecom_email]   # terminal 2

Without an email it registers a throwaway user, who has no orders. With the email of an ecom
customer it logs in as that customer and also asks about their orders. Costs a few fractions of a
cent. Leaves throwaway users in the dev agent DB.
"""

from __future__ import annotations

import sys
import time
import uuid

import httpx

BASE = "http://localhost:8000"
PASSWORD = "smoke-pass-123"
results: list[bool] = []


def check(label: str, ok: bool, detail: str = "") -> None:
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {label}  {detail}".rstrip())


def register(client: httpx.Client, label: str) -> dict[str, str]:
    email = f"smoke.{label}.{uuid.uuid4().hex[:8]}@example.com"
    response = client.post("/auth/register", json={"email": email, "password": PASSWORD})
    assert response.status_code == 201, response.text
    return {"Authorization": f"Bearer {response.json()['token']}"}


def login_ecom(client: httpx.Client, email: str) -> dict[str, str]:
    response = client.post("/auth/login", json={"email": email})
    body = response.json()
    assert response.status_code == 200 and body.get("status") == "authenticated", response.text
    return {"Authorization": f"Bearer {body['token']}"}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    ecom_email = sys.argv[1] if len(sys.argv) > 1 else None

    with httpx.Client(base_url=BASE, timeout=60.0) as client:

        def chat(headers, message, conversation_id=None):
            body = {"message": message}
            if conversation_id:
                body["conversation_id"] = conversation_id
            started = time.monotonic()
            response = client.post("/chat", json=body, headers=headers)
            return response, time.monotonic() - started

        health = client.get("/health")
        check("health", health.status_code == 200 and health.json()["status"] == "ok")

        headers = login_ecom(client, ecom_email) if ecom_email else register(client, "a")

        response, _ = chat({}, "hi")
        check("no token is rejected", response.status_code == 401)

        response, seconds = chat(headers, "Hi, how are you?")
        body = response.json() if response.status_code == 200 else {}
        check(
            "small talk completes",
            response.status_code == 200 and body.get("status") == "completed",
            f"{seconds:.2f}s  {body.get('reply', response.text)!r}",
        )
        conversation_id = body.get("conversation_id")

        response, seconds = chat(headers, "Show me my recent orders", conversation_id)
        body = response.json() if response.status_code == 200 else {}
        check(
            "orders question completes in the same conversation",
            response.status_code == 200
            and body.get("conversation_id") == conversation_id
            and body.get("status") == "completed",
            f"{seconds:.2f}s",
        )
        print(f"      reply: {body.get('reply', response.text)}")

        response, seconds = chat(headers, "Thanks!", conversation_id)
        check("follow-up completes", response.status_code == 200, f"{seconds:.2f}s")

        stranger = register(client, "b")
        foreign, _ = chat(stranger, "peek", conversation_id)
        unknown, _ = chat(stranger, "peek", "00000000-0000-0000-0000-000000000000")
        check(
            "someone else's conversation looks like a missing one",
            foreign.status_code == 404 and foreign.json() == unknown.json(),
        )

        smuggled = client.post(
            "/chat", json={"message": "hi", "customer_id": "CUS-EVIL99"}, headers=headers
        )
        check("a customer_id in the body is rejected", smuggled.status_code == 422)

        blank = client.post("/chat", json={"message": "   "}, headers=headers)
        check("a blank message is rejected", blank.status_code == 422)

    passed = sum(results)
    print(f"\n{passed}/{len(results)} checks passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
