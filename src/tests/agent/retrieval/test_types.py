"""Pydantic contract tests for the four retrieval types."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from support_agent.agent.retrieval.types import (
    QueryResult,
    RetrievalError,
    RetrievedBundle,
    RetrievedChunk,
)


def _chunk(**overrides: object) -> RetrievedChunk:
    base: dict[str, object] = dict(
        chunk_id="c1",
        doc_id="d1",
        source="amazon_in",
        source_collection="rag_voyage-4_structural",
        text="Returns FAQ\n1. What can I return?\n- Items listed...",
        raw_text="- Items listed...",
        title="Returns and Replacements - FAQ",
        heading_path=("Returns and Replacements - FAQ", "1. What can I return?"),
        source_url="",
        authority_level="house_policy",
        doc_type="help_page",
        language="en",
        score=0.5,
        rank=1,
    )
    base.update(overrides)
    return RetrievedChunk(**base)  # type: ignore[arg-type]


def test_retrieved_chunk_minimal_defaults() -> None:
    c = _chunk()
    assert c.matched_query_indices == ()
    assert c.section_number is None
    assert c.provision_label is None
    assert c.topic is None


def test_retrieved_chunk_rejects_extra_field() -> None:
    with pytest.raises(ValidationError):
        _chunk(bogus="x")


def test_retrieved_chunk_is_frozen() -> None:
    c = _chunk()
    with pytest.raises(ValidationError):
        c.chunk_id = "other"  # type: ignore[misc]


def test_retrieved_chunk_rank_must_be_positive() -> None:
    with pytest.raises(ValidationError):
        _chunk(rank=0)


def test_retrieved_chunk_heading_path_coerced_to_tuple() -> None:
    c = _chunk(heading_path=["a", "b"])
    assert c.heading_path == ("a", "b")
    assert isinstance(c.heading_path, tuple)


def test_retrieved_chunk_matched_indices_coerced_to_tuple() -> None:
    c = _chunk(matched_query_indices=[0, 2])
    assert c.matched_query_indices == (0, 2)
    assert isinstance(c.matched_query_indices, tuple)


def test_query_result_defaults() -> None:
    qr = QueryResult(text="t", canonical="t", candidate_count=5, hit_count=2, truncated=False)
    assert qr.error is None


def test_query_result_rejects_negative_counts() -> None:
    with pytest.raises(ValidationError):
        QueryResult(
            text="t",
            canonical="t",
            candidate_count=-1,
            hit_count=0,
            truncated=False,
        )


def test_retrieval_error_query_index_ge_0() -> None:
    with pytest.raises(ValidationError):
        RetrievalError(query_index=-1, code="X", message="m")


def test_bundle_rejects_unknown_status() -> None:
    with pytest.raises(ValidationError):
        RetrievedBundle(
            status="banana",  # type: ignore[arg-type]
            total_candidates_searched=0,
            latency_ms=0,
        )


def test_bundle_default_tuples_are_empty() -> None:
    b = RetrievedBundle(status="ok", total_candidates_searched=0, latency_ms=0)
    assert b.chunks == ()
    assert b.queries == ()
    assert isinstance(b.chunks, tuple)
    assert isinstance(b.queries, tuple)


def test_bundle_is_frozen() -> None:
    b = RetrievedBundle(status="ok", total_candidates_searched=0, latency_ms=0)
    with pytest.raises(ValidationError):
        b.status = "error"  # type: ignore[misc]


def test_bundle_rejects_negative_latency() -> None:
    with pytest.raises(ValidationError):
        RetrievedBundle(status="ok", total_candidates_searched=0, latency_ms=-1)
