"""End-to-end smoke test against a running dev server. Prints a labelled pass/fail per check."""

import sys

import httpx

BASE = "http://localhost:8000"
ECOM_EMAIL = "annepakajagadeesh28@gmail.com"
NEW_EMAIL = "smoke.user@example.com"
NEW_PASSWORD = "hunter2222"


def call(client: httpx.Client, method: str, path: str, **kwargs) -> httpx.Response:
    resp = client.request(method, f"{BASE}{path}", **kwargs)
    print(f"\n{method} {path} -> {resp.status_code}")
    print(resp.text)
    return resp


def main() -> int:
    failures = 0

    with httpx.Client(timeout=10.0) as c:
        # health
        r = call(c, "GET", "/health")
        if r.json().get("status") != "ok":
            failures += 1

        # existing ecom customer → authenticated
        r = call(c, "POST", "/auth/login", json={"email": ECOM_EMAIL})
        if r.json().get("status") != "authenticated":
            failures += 1
            return 1  # later checks need a token
        ecom_token = r.json()["token"]

        # /me with that token
        r = call(c, "GET", "/auth/me", headers={"Authorization": f"Bearer {ecom_token}"})
        if r.json().get("ecom_customer_id") is None:
            failures += 1

        # unknown email → needs_registration
        r = call(c, "POST", "/auth/login", json={"email": NEW_EMAIL})
        if r.json().get("status") != "needs_registration":
            failures += 1

        # register → 201 + token (409 is fine if you've run this before)
        r = call(c, "POST", "/auth/register", json={"email": NEW_EMAIL, "password": NEW_PASSWORD})
        if r.status_code not in (201, 409):
            failures += 1

        # login again → needs_password
        r = call(c, "POST", "/auth/login", json={"email": NEW_EMAIL})
        if r.json().get("status") != "needs_password":
            failures += 1

        # login-password → authenticated
        r = call(
            c,
            "POST",
            "/auth/login-password",
            json={"email": NEW_EMAIL, "password": NEW_PASSWORD},
        )
        if r.json().get("status") != "authenticated":
            failures += 1
        agent_token = r.json()["token"]

        # /me with the agent-registered token — ecom_customer_id should be null
        r = call(c, "GET", "/auth/me", headers={"Authorization": f"Bearer {agent_token}"})
        if r.json().get("ecom_customer_id") is not None:
            failures += 1

        # wrong password → 401 INVALID_CREDENTIALS
        r = call(
            c,
            "POST",
            "/auth/login-password",
            json={"email": NEW_EMAIL, "password": "wrongwrong"},
        )
        if r.status_code != 401 or r.json().get("error", {}).get("code") != "INVALID_CREDENTIALS":
            failures += 1

        # /me without a token → 401 UNAUTHENTICATED
        r = call(c, "GET", "/auth/me")
        if r.status_code != 401:
            failures += 1

    print(f"\n{'PASS' if failures == 0 else 'FAIL'}  ({failures} failed checks)")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
