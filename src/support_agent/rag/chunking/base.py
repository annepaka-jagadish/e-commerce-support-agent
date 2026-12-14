import hashlib
import re
import uuid  # add at top if not there
from typing import Any

from pydantic import BaseModel, ConfigDict

from ..models import ParsedDocument


class Chunk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    doc_id: str
    source: str
    strategy: str
    ordinal: int
    raw_text: str
    embed_text: str
    heading_path: list[str]
    metadata: dict[str, Any]
    char_start: int
    char_end: int
    token_count: int
    content_hash: str
    prev_chunk_id: str | None = None
    next_chunk_id: str | None = None


def count_tokens(text: str) -> int:
    """Whitespace-split × 1.3 — safe over-estimate of BPE tokens for English prose."""
    return int(len(text.split()) * 1.3)


def build_chunk_id(strategy: str, doc_id: str, heading_path: list[str], ordinal: int) -> str:
    """Stable id: depends on (strategy, doc_id, heading_path, ordinal), not on text.
    Returns UUID5 (Qdrant-compatible). Same input → same id, always."""
    payload = "|".join([strategy, doc_id, "/".join(heading_path), str(ordinal)])
    return str(uuid.uuid5(uuid.NAMESPACE_URL, payload))


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def split_oversized(text: str, max_tokens: int = 500, overlap_sents: int = 1) -> list[str]:
    if count_tokens(text) <= max_tokens:
        return [text]
    sentences = re.split(r"(?<=[.!?])\s+", text)
    parts: list[str] = []
    buf: list[str] = []
    buf_tokens = 0
    for s in sentences:
        s_t = count_tokens(s)
        if buf and buf_tokens + s_t > max_tokens:
            parts.append(" ".join(buf))
            buf = buf[-overlap_sents:] if overlap_sents else []
            buf_tokens = sum(count_tokens(b) for b in buf)
        buf.append(s)
        buf_tokens += s_t
    if buf:
        parts.append(" ".join(buf))
    return parts


def base_metadata(doc: ParsedDocument) -> dict[str, Any]:
    """Fields carried on every chunk from the source doc."""
    return {
        "doc_type": doc.doc_type.value,
        "layer": doc.layer.value,
        "store": doc.store,
        "authority_level": doc.authority_level.value,
        "language": doc.language.value,
        "source_url": doc.source_url,
        "title": doc.title,
        "effective_date": doc.effective_date.isoformat() if doc.effective_date else None,
    }


def link_neighbors(chunks: list[Chunk]) -> None:
    """Two-pass contract: caller must assign all chunk_ids FIRST, then call this."""
    for i, ch in enumerate(chunks):
        ch.prev_chunk_id = chunks[i - 1].chunk_id if i > 0 else None
        ch.next_chunk_id = chunks[i + 1].chunk_id if i < len(chunks) - 1 else None
