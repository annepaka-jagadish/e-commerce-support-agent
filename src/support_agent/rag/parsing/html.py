import re
from html import unescape

import trafilatura

from ..models import RawExtraction

H1_RE = re.compile(r"<h1[^>]*>(.*?)</h1>", re.IGNORECASE | re.DOTALL)
TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
TAG_RE = re.compile(r"<[^>]+>")
AMAZON_TITLE_SUFFIX = re.compile(r"\s*[-|:]\s*Amazon\.in\s*$", re.IGNORECASE)


def extract_html(raw_bytes: bytes, *, doc_id: str, source: str, source_url: str) -> RawExtraction:
    html = raw_bytes.decode("utf-8", errors="replace")
    md = (
        trafilatura.extract(
            html,
            output_format="markdown",
            include_tables=True,
            include_links=False,
            include_formatting=True,
            favor_recall=False,
        )
        or ""
    )
    title = ""
    h1 = H1_RE.search(html)
    if h1:
        title = unescape(TAG_RE.sub("", h1.group(1))).strip()
    if not title:
        t = TITLE_RE.search(html)
        if t:
            title = unescape(TAG_RE.sub("", t.group(1))).strip()
    title = AMAZON_TITLE_SUFFIX.sub("", title).strip()
    return RawExtraction(
        doc_id=doc_id,
        source=source,
        source_url=source_url,
        raw_title=title,
        raw_markdown=md,
        extractor="html",
    )
