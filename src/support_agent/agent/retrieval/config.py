"""Retrieval configuration; bootstrap builds it from Settings."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType


@dataclass(frozen=True, slots=True)
class RetrievalConfig:
    candidate_depth: int = 10
    rrf_k: int = 60
    max_queries: int = 3
    per_query_k: Mapping[int, int] = field(default_factory=lambda: {1: 6, 2: 4, 3: 3})
    query_timeout_seconds: float = 15.0
    total_timeout_seconds: float = 30.0
    embed_batch_size: int = 64
    query_char_limit: int = 1000
    collection: str = "rag_voyage-4_structural"
    extra_collections: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "per_query_k", MappingProxyType(dict(self.per_query_k)))
        if self.candidate_depth < 1:
            raise ValueError("candidate_depth must be >= 1")
        if self.rrf_k < 1:
            raise ValueError("rrf_k must be >= 1")
        if self.max_queries < 1:
            raise ValueError("max_queries must be >= 1")
        if self.query_timeout_seconds <= 0:
            raise ValueError("query_timeout_seconds must be > 0")
        if self.total_timeout_seconds <= 0:
            raise ValueError("total_timeout_seconds must be > 0")
        if self.total_timeout_seconds <= self.query_timeout_seconds:
            raise ValueError("total_timeout_seconds must exceed query_timeout_seconds")
        if self.embed_batch_size < 1:
            raise ValueError("embed_batch_size must be >= 1")
        if self.query_char_limit < 1:
            raise ValueError("query_char_limit must be >= 1")
        if not self.collection:
            raise ValueError("collection must not be empty")
        if any(not c for c in self.extra_collections):
            raise ValueError("extra_collections must not contain empty names")
        if self.collection in self.extra_collections:
            raise ValueError("collection must not appear in extra_collections")

        for n in range(1, self.max_queries + 1):
            if n not in self.per_query_k:
                raise ValueError(f"per_query_k missing entry for N={n}")
            if self.per_query_k[n] < 1:
                raise ValueError(f"per_query_k[{n}] must be >= 1")
