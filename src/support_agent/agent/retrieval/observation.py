"""Turn a RetrievedBundle into a JSON-safe observation dict.

Fencing and per-string truncation happen in `prompts.context_builder` when the
ToolStep is turned into provider messages, so this module only shapes the data.
"""

from __future__ import annotations

from typing import Any

from support_agent.agent.retrieval.types import RetrievedBundle, RetrievedChunk


def _chunk(c: RetrievedChunk) -> dict[str, Any]:
    return {
        "rank": c.rank,
        "score": round(c.score, 4),
        "doc_id": c.doc_id,
        "title": c.title,
        "heading_path": list(c.heading_path),
        "section_number": c.section_number,
        "source_url": c.source_url,
        "authority_level": c.authority_level,
        "doc_type": c.doc_type,
        "text": c.raw_text,
        "matched_query_indices": list(c.matched_query_indices),
    }


def render_observation(bundle: RetrievedBundle) -> dict[str, Any]:
    return {
        "status": bundle.status,
        "queries": [
            {
                "text": q.text,
                "hits": q.hit_count,
                "candidates": q.candidate_count,
                "truncated": q.truncated,
                "error": (
                    None if q.error is None else {"code": q.error.code, "message": q.error.message}
                ),
            }
            for q in bundle.queries
        ],
        "passages": [_chunk(c) for c in bundle.chunks],
        "latency_ms": bundle.latency_ms,
    }
