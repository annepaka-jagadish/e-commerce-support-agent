"""Probe Amazon.in help pages before designing the crawler.

Checks: robots.txt (real parser), page content quality, and link discovery.
Throwaway tool; nothing here is part of the ingestion slice.

Run from the repo root:
    uv run --with trafilatura python scripts/probe_amazon_help.py
"""

import json
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib import robotparser
from urllib.parse import parse_qs, urljoin, urlparse

import httpx
import trafilatura

BASE = "https://www.amazon.in"
SEED = f"{BASE}/gp/help/customer/display.html?nodeId=201149900"
UA = "support-agent-research/0.1"
OUT = Path("data/raw/probe_links.json")


class LinkCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[tuple[str, str]] = []
        self._href: str | None = None
        self._text: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self._href = dict(attrs).get("href")
            self._text = []

    def handle_data(self, data):
        if self._href is not None and data.strip():
            self._text.append(data.strip())

    def handle_endtag(self, tag):
        if tag == "a" and self._href is not None:
            self.links.append((self._href, " ".join(self._text)))
            self._href = None


def main() -> None:
    client = httpx.Client(headers={"User-Agent": UA}, follow_redirects=True, timeout=20)

    robots = client.get(f"{BASE}/robots.txt")
    rp = robotparser.RobotFileParser()
    rp.parse(robots.text.splitlines())  # parse manually: urllib's own fetch can be blocked
    print(f"robots.txt: HTTP {robots.status_code}, seed allowed = {rp.can_fetch(UA, SEED)}")

    page = client.get(SEED)
    html = page.text
    title = re.search(r"<title>(.*?)</title>", html, re.S | re.I)
    text = trafilatura.extract(html, include_tables=True, output_format="markdown") or ""
    print(f"page: HTTP {page.status_code}, {len(html):,} bytes of HTML")
    print(f"title: {title.group(1).strip() if title else None}")
    print(f"extracted: {len(text):,} chars, {len(text.split()):,} words")
    print("--- first 600 chars of extracted text ---")
    print(text[:600])
    print("--- end ---")

    collector = LinkCollector()
    collector.feed(html)
    nodes: dict[str, str] = {}
    for href, label in collector.links:
        url = urljoin(BASE, href)
        parsed = urlparse(url)
        if "/gp/help/customer/display.html" not in parsed.path:
            continue
        node = parse_qs(parsed.query).get("nodeId", [None])[0]
        if node and node not in nodes:
            nodes[node] = label
    print(f"help links found: {len(nodes)} unique nodeIds")
    for node, label in list(nodes.items())[:40]:
        print(f"  {node}  {label[:70]}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(nodes, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved all {len(nodes)} links to {OUT}")


if __name__ == "__main__":
    main()
