import re

from .chunking.base import Chunk

LEGAL_DOC_TYPES = {"statute", "regulation", "circular"}

# First match wins. Order: specific → general.
TOPIC_RULES: list[tuple[str, re.Pattern]] = [
    ("returns", re.compile(r"\b(return|replace|warranty|exchange|damaged|defective)\b", re.I)),
    ("refunds", re.compile(r"\b(refund|money back|reimburse)\b", re.I)),
    ("cancellation", re.compile(r"\bcancel", re.I)),
    ("shipping", re.compile(r"\b(ship|deliver|courier|track|package|dispatched)\b", re.I)),
    ("addresses", re.compile(r"\b(address|pin ?code|delivery location)\b", re.I)),
    ("payments", re.compile(r"\b(pay|upi|card|cod|emi|net banking|wallet|transaction)\b", re.I)),
    ("account", re.compile(r"\b(account|sign in|login|profile)\b", re.I)),
    ("orders", re.compile(r"\border\b", re.I)),
]

WINDOW_DAYS_RE = re.compile(r"\b\d+\s+(working\s+)?days?\b", re.I)
RETAILER_WINDOW_HINT_RE = re.compile(r"(return window|refund timeline|replacement policy)", re.I)


def classify_topic(chunk: Chunk) -> str:
    if chunk.metadata.get("doc_type") in LEGAL_DOC_TYPES:
        return "legal"
    haystack = " ".join(chunk.heading_path) + " " + chunk.raw_text[:400]
    for topic, pat in TOPIC_RULES:
        if pat.search(haystack):
            return topic
    return "general"


def classify_window_source(chunk: Chunk) -> str:
    dt = chunk.metadata.get("doc_type", "")
    if dt in LEGAL_DOC_TYPES:
        return "law" if WINDOW_DAYS_RE.search(chunk.raw_text[:500]) else "none"
    if dt in ("help_page", "faq", "policy") and (
        WINDOW_DAYS_RE.search(chunk.raw_text[:500])
        or RETAILER_WINDOW_HINT_RE.search(chunk.raw_text)
    ):
        return "retailer_reference"
    return "none"


def enrich_chunk(chunk: Chunk) -> Chunk:
    """Add topic + window_source to metadata. chunk_id and content_hash are unchanged."""
    meta = dict(chunk.metadata)
    meta["topic"] = classify_topic(chunk)
    meta["window_source"] = classify_window_source(chunk)
    return chunk.model_copy(update={"metadata": meta})


def enrich_all(chunks: list[Chunk]) -> list[Chunk]:
    return [enrich_chunk(c) for c in chunks]
