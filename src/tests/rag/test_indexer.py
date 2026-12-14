import uuid
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from support_agent.rag.cache import EmbeddingCache
from support_agent.rag.chunking.base import Chunk
from support_agent.rag.indexing.indexer import index_strategy
from support_agent.rag.indexing.store import build_vector_store


class FakeEmbedder:
    def get_text_embedding_batch(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * 8 for _ in texts]

    def get_text_embedding(self, text: str) -> list[float]:
        return [0.1] * 8


def _chunk(chunk_id_seed: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id_seed)),
        doc_id="doc1",
        source="amazon_in",
        strategy="structural",
        ordinal=0,
        raw_text=text,
        embed_text=f"heading\n{text}",
        heading_path=["heading"],
        metadata={
            "doc_type": "help_page",
            "layer": "l1_house_help",
            "store": "house",
            "authority_level": "house_policy",
            "language": "en",
            "source_url": "",
            "title": "T",
            "effective_date": None,
            "topic": "returns",
            "window_source": "none",
        },
        char_start=0,
        char_end=len(text),
        token_count=5,
        content_hash=f"hash_{chunk_id_seed}",
        prev_chunk_id=None,
        next_chunk_id=None,
    )


@pytest.fixture
def client() -> QdrantClient:
    return QdrantClient(":memory:")


@pytest.fixture
def store(client: QdrantClient):
    return build_vector_store("test_idx", client=client, enable_hybrid=False)


@pytest.fixture
def cache(tmp_path: Path) -> EmbeddingCache:
    return EmbeddingCache("fake/model", root=tmp_path)


def test_index_puts_chunks_in_qdrant(client, store, cache) -> None:
    chunks = [_chunk("a", "one"), _chunk("b", "two")]
    stats = index_strategy(
        "structural",
        chunks=chunks,
        embed_model=FakeEmbedder(),
        embed_cache=cache,
        vector_store=store,
    )
    assert stats.total_chunks == 2
    assert stats.cache_misses == 2
    assert client.count("test_idx").count == 2


def test_second_run_hits_cache(client, store, cache) -> None:
    chunks = [_chunk("a", "one"), _chunk("b", "two")]
    index_strategy(
        "structural",
        chunks=chunks,
        embed_model=FakeEmbedder(),
        embed_cache=cache,
        vector_store=store,
    )
    stats = index_strategy(
        "structural",
        chunks=chunks,
        embed_model=FakeEmbedder(),
        embed_cache=cache,
        vector_store=store,
    )
    assert stats.cache_hits == 2
    assert stats.cache_misses == 0
    assert client.count("test_idx").count == 2
