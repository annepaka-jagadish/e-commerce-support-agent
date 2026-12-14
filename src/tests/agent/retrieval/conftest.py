"""Shared fakes for retrieval service tests."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pytest

from support_agent.agent.retrieval.config import RetrievalConfig
from support_agent.agent.retrieval.service import RagRetriever
from support_agent.agent.retrieval.types import SearchHit, SparseVector


def make_payload(chunk_id: str, **overrides: Any) -> dict[str, Any]:
    p: dict[str, Any] = {
        "doc_id": chunk_id,
        "source": "amazon_in",
        "text": f"text-{chunk_id}",
        "raw_text": f"raw-{chunk_id}",
        "title": f"Title {chunk_id}",
        "heading_path": ["Section", f"Leaf {chunk_id}"],
        "section_number": None,
        "provision_label": None,
        "source_url": "",
        "authority_level": "house_policy",
        "doc_type": "help_page",
        "topic": "returns",
        "language": "en",
    }
    p.update(overrides)
    return p


def make_hit(
    chunk_id: str,
    score: float,
    source_collection: str,
    payload: dict[str, Any] | None = None,
) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        score=score,
        source_collection=source_collection,
        payload=payload or make_payload(chunk_id),
    )


class FakeDenseEmbedder:
    def __init__(self, vectors: dict[str, list[float]] | None = None) -> None:
        self.vectors = vectors or {}
        self.calls: list[list[str]] = []

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [self.vectors.get(t, [0.1, 0.2, 0.3]) for t in texts]


class FakeSparseEncoder:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    async def encode(self, texts: list[str]) -> list[SparseVector]:
        self.calls.append(list(texts))
        return [SparseVector(indices=(0,), values=(1.0,)) for _ in texts]


class FakeSearcher:
    def __init__(
        self,
        on_search: Callable[..., Any] | None = None,
    ) -> None:
        self.on_search = on_search
        self.calls: list[tuple[str, str, Any, int]] = []

    async def search(
        self,
        collection: str,
        vector_name: str,
        vector: list[float] | SparseVector,
        *,
        limit: int,
    ) -> list[SearchHit]:
        self.calls.append((collection, vector_name, vector, limit))
        if self.on_search is None:
            return []
        result = self.on_search(collection, vector_name, vector, limit)
        if asyncio.iscoroutine(result):
            return await result
        return result


@dataclass
class Harness:
    retriever: RagRetriever
    embedder: FakeDenseEmbedder
    encoder: FakeSparseEncoder
    searcher: FakeSearcher


def build_harness(
    config: RetrievalConfig,
    *,
    on_search: Callable[..., Any] | None = None,
    embedder: FakeDenseEmbedder | None = None,
    encoder: FakeSparseEncoder | None = None,
    searcher: FakeSearcher | None = None,
) -> Harness:
    embedder = embedder or FakeDenseEmbedder()
    encoder = encoder or FakeSparseEncoder()
    searcher = searcher or FakeSearcher(on_search)
    retriever = RagRetriever(
        embedder=embedder,
        encoder=encoder,
        searcher=searcher,
        config=config,
    )
    return Harness(retriever, embedder, encoder, searcher)


@pytest.fixture
def config() -> RetrievalConfig:
    return RetrievalConfig(query_timeout_seconds=0.1, total_timeout_seconds=0.5)
