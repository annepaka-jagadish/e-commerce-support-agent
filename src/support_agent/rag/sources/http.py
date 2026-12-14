"""Polite HTTP client: honest UA, jittered delay, robots.txt, backoff, block detection."""

import random
import time
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import httpx

from support_agent.rag.errors import FetchBlocked

BLOCK_MARKERS = (
    "enter the characters you see below",
    "api-services-support@amazon.com",
    "captcha",
    "access denied",
)


class PoliteClient:
    def __init__(
        self,
        user_agent: str = "support-agent-research/0.1 (portfolio project)",
        min_delay: float = 2.5,
        max_delay: float = 3.5,
        max_retries: int = 3,
        max_consecutive_blocks: int = 3,
        timeout: float = 20.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._client = httpx.Client(
            headers={"User-Agent": user_agent, "Accept-Language": "en-IN,en;q=0.9"},
            follow_redirects=True,
            timeout=timeout,
            transport=transport,
        )
        self._ua = user_agent
        self._delay = (min_delay, max_delay)
        self._retries = max_retries
        self._max_blocks = max_consecutive_blocks
        self._blocks = 0
        self._last = 0.0
        self._robots: dict[str, RobotFileParser] = {}

    def close(self) -> None:
        self._client.close()

    def allowed(self, url: str) -> bool:
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        rp = self._robots.get(origin)
        if rp is None:
            rp = RobotFileParser()
            try:
                r = self._client.get(f"{origin}/robots.txt")
                rp.parse(r.text.splitlines() if r.status_code == 200 else [])
            except httpx.HTTPError:
                rp.parse([])
            self._robots[origin] = rp
        return rp.can_fetch(self._ua, url)

    def _sleep(self) -> None:
        wait = random.uniform(*self._delay) - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)

    def get(self, url: str) -> httpx.Response:
        """GET with delay and backoff. Raises FetchBlocked on repeated blocks."""
        if not self.allowed(url):
            raise FetchBlocked(f"robots.txt disallows {url}")
        resp: httpx.Response | None = None
        for attempt in range(self._retries):
            self._sleep()
            try:
                resp = self._client.get(url)
            except httpx.HTTPError:
                resp = None
            self._last = time.monotonic()
            if resp is not None and resp.status_code not in (429, 503):
                break
            time.sleep(2**attempt * 5)
        if resp is None or resp.status_code in (403, 429, 503) or self._looks_blocked(resp):
            self._blocks += 1
            if self._blocks >= self._max_blocks:
                raise FetchBlocked(f"{self._blocks} blocked responses in a row, stopping")
            raise FetchBlocked(f"blocked or failed: {url}")
        self._blocks = 0
        return resp

    @staticmethod
    def _looks_blocked(resp: httpx.Response) -> bool:
        low = resp.text.lower()
        return (
            resp.status_code == 200 and any(m in low for m in BLOCK_MARKERS) and len(low) < 60_000
        )
