"""Smoke test for POST /chat/stream.

Usage:
    uv run python scripts/smoke_chat_stream.py <ecom-customer-email> [message]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

import httpx


async def _login(client: httpx.AsyncClient, email: str) -> str:
    r = await client.post("/auth/login", json={"email": email})
    r.raise_for_status()
    body = r.json()
    if body.get("status") != "authenticated":
        raise SystemExit(f"login did not return a token: {body}")
    return body["token"]


async def _run(base_url: str, email: str, message: str) -> int:
    async with httpx.AsyncClient(base_url=base_url, timeout=180.0) as client:
        token = await _login(client, email)
        headers = {"Authorization": f"Bearer {token}"}
        async with client.stream(
            "POST", "/chat/stream", json={"message": message}, headers=headers
        ) as r:
            if r.status_code != 200:
                print(f"FAIL: status {r.status_code}: {await r.aread()}")
                return 1
            if not r.headers["content-type"].startswith("text/event-stream"):
                print(f"FAIL: unexpected content-type {r.headers['content-type']}")
                return 1

            events: list[tuple[str, dict]] = []
            current: str | None = None
            async for line in r.aiter_lines():
                if line.startswith("event: "):
                    current = line[len("event: ") :]
                elif line.startswith("data: "):
                    events.append((current or "?", json.loads(line[len("data: ") :])))
                    current = None

    if not events:
        print("FAIL: no events received")
        return 1

    names = [e[0] for e in events]
    if names[0] != "turn_started":
        print(f"FAIL: first event was {names[0]!r}, expected turn_started")
        return 1
    if names[-1] not in ("final", "error"):
        print(f"FAIL: last event was {names[-1]!r}, expected final or error")
        return 1

    text = "".join(d["delta"] for n, d in events if n == "text_delta")
    final_meta = next((d for n, d in events if n == "final"), None)

    print(f"PASS: {len(events)} events")
    print(f"  turn_started: {events[0][1]['turn_id']}")
    print(f"  text_deltas:  {len([n for n in names if n == 'text_delta'])}")
    print(f"  final:        {final_meta['outcome'] if final_meta else 'error'}")
    print(f"  reply:        {text[:120]}{'...' if len(text) > 120 else ''}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("email", help="ecom customer email to log in as")
    ap.add_argument("message", nargs="?", default="What is your return window?")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = ap.parse_args()
    return asyncio.run(_run(args.base_url, args.email, args.message))


if __name__ == "__main__":
    sys.exit(main())
