"""Layer 1: Amazon.in buyer-facing help pages (store=house). Acquisition only."""

import re
from collections import deque
from html.parser import HTMLParser

from support_agent.rag import manifest as mf
from support_agent.rag.errors import FetchBlocked
from support_agent.rag.paths import manifest_path, raw_dir
from support_agent.rag.sources.http import PoliteClient

SOURCE = "amazon_in"
BASE = "https://www.amazon.in/gp/help/customer/display.html?nodeId="
SEEDS = ["201149900", "200507590", "508510", "GNW5VKFXMF72FFMR", "202111910"]
ALLOW = re.compile(
    r"return|refund|replace|cancel|address|deliver|track|shipp|payment|pay on delivery|"
    r"gift card|protection|contact|a-to-z|damaged|defective|wrong|pick.?up|order|"
    r"warranty|invoice|amazon pay|self.?ship",
    re.I,
)
DENY = re.compile(
    r"privacy|conditions of use|interest.based|\bads\b|\bsell(er|ing)?\b|prime video|"
    r"kindle|alexa|business|gift receipt|photos|loan|fastag|lpg|cable|fixed deposit|"
    r"recharge|bill pay|insurance|education fee|pharmacy|fresh|covid|credit card bill|"
    r"kyc|scam|subscribe|subscription|extended warranty|smartphone|brand manufacturer",
    re.I,
)
NODE_RE = re.compile(r"nodeId=([A-Za-z0-9]+)")


def canonical(node: str) -> str:
    """`G202111910` and `202111910` are the same page."""
    return node[1:] if re.fullmatch(r"G\d+", node) else node


class _Page(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[tuple[str, str]] = []
        self.title = ""
        self.h1 = ""
        self._href: str | None = None
        self._buf: list[str] = []
        self._in: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            self._href = dict(attrs).get("href") or ""
            self._buf = []
        elif tag in ("title", "h1") and not getattr(self, tag):
            self._in = tag

    def handle_data(self, data: str) -> None:
        if self._href is not None:
            self._buf.append(data)
        if self._in:
            setattr(self, self._in, getattr(self, self._in) + data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._href is not None:
            self.links.append((self._href, " ".join("".join(self._buf).split())))
            self._href = None
        elif tag == self._in:
            self._in = None


def parse_page(html: str) -> tuple[str | None, list[tuple[str, str]]]:
    p = _Page()
    p.feed(html)
    title = " ".join((p.h1 or p.title).split()) or None
    out = []
    for href, text in p.links:
        m = NODE_RE.search(href)
        if m and "/gp/help" in href:
            out.append((canonical(m.group(1)), text))
    return title, out


def wanted(text: str) -> bool:
    return bool(text) and bool(ALLOW.search(text)) and not DENY.search(text)


def crawl(max_pages: int = 250, max_depth: int = 2, client: PoliteClient | None = None) -> None:
    client = client or PoliteClient()
    rdir, mpath = raw_dir(SOURCE), manifest_path(SOURCE)
    done = mf.load(mpath)
    queue: deque[tuple[str, int, str | None]] = deque((canonical(s), 0, None) for s in SEEDS)
    seen: set[str] = set()
    fetched = 0
    try:
        while queue and len(seen) < max_pages:
            node, depth, parent = queue.popleft()
            if node in seen:
                continue
            seen.add(node)
            url, f = BASE + node, rdir / f"{node}.html"
            prev = done.get(node)
            if prev and prev.status == 200 and f.exists():
                html = f.read_text(encoding="utf-8")
                print(f"[cached] {node}")
            else:
                try:
                    resp = client.get(url)
                except FetchBlocked as e:
                    print(f"[blocked or failed] {node}: {e}")
                    if "in a row" in str(e):
                        break
                    continue
                html = resp.text
                title, _ = parse_page(html)
                if title and title.startswith("We are sorry"):
                    print(f"[dead page] {node}")
                    continue
                f.write_text(html, encoding="utf-8")
                mf.append(
                    mpath,
                    mf.ManifestEntry(
                        source=SOURCE,
                        doc_id=node,
                        url=url,
                        title=title,
                        status=resp.status_code,
                        bytes=len(html.encode()),
                        content_hash=mf.sha256_text(html),
                        fetched_at=mf.now_iso(),
                        layer=1,
                        store="house",
                        doc_type="help_page",
                        license_note=(
                            "Amazon.in help page, copyrighted; manifest only, not committed text"
                        ),
                        depth=depth,
                        discovered_from=parent,
                    ),
                )
                fetched += 1
                print(f"[{resp.status_code}] d{depth} {node} {title}")
            if depth < max_depth:
                _, links = parse_page(html)
                for n, text in links:
                    if n not in seen and wanted(text):
                        queue.append((n, depth + 1, node))
    finally:
        client.close()
    print(f"done: {len(seen)} pages visited, {fetched} newly fetched. manifest: {mpath}")
