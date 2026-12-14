"""RetrievalConfig validation and immutability tests."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from types import MappingProxyType

import pytest

from support_agent.agent.retrieval.config import RetrievalConfig


def test_defaults_are_valid() -> None:
    c = RetrievalConfig()
    assert c.candidate_depth == 10
    assert c.rrf_k == 60
    assert c.max_queries == 3
    assert c.per_query_k[1] == 6
    assert c.per_query_k[2] == 4
    assert c.per_query_k[3] == 3
    assert c.query_timeout_seconds == 15.0
    assert c.total_timeout_seconds == 30.0
    assert c.collection == "rag_voyage-4_structural"
    assert c.embed_batch_size == 64
    assert c.query_char_limit == 1000


def test_frozen() -> None:
    c = RetrievalConfig()
    with pytest.raises(FrozenInstanceError):
        c.candidate_depth = 20  # type: ignore[misc]


def test_per_query_k_is_mapping_proxy() -> None:
    c = RetrievalConfig()
    assert isinstance(c.per_query_k, MappingProxyType)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"candidate_depth": 0},
        {"rrf_k": 0},
        {"max_queries": 0},
        {"query_timeout_seconds": 0},
        {"total_timeout_seconds": 0},
        {"total_timeout_seconds": 3.0, "query_timeout_seconds": 5.0},
        {"collection": ""},
        {"embed_batch_size": 0},
        {"query_char_limit": 0},
        {"per_query_k": {1: 6}},  # missing entries for N=2, N=3
        {"per_query_k": {1: 6, 2: 4, 3: 0}},  # zero cap
    ],
)
def test_rejects_invalid(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        RetrievalConfig(**kwargs)  # type: ignore[arg-type]
