"""Adapter unit tests — no network, no real Airouter, no real model weights."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client import models as qdrant_models

from support_agent.agent.retrieval.adapters import (
    AirouterDenseEmbedder,
    FastembedSparseEncoder,
    QdrantSearcher,
)
from support_agent.agent.retrieval.types import SparseVector


class _FakeDenseModel:
    def get_text_embedding_batch(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        return [[float(len(t)), 0.5, 0.25] for t in texts]


class _FakeSparseEmbedding:
    def __init__(self, indices: list[int], values: list[float]) -> None:
        self.indices = np.array(indices)
        self.values = np.array(values)


class _FakeSparseModel:
    def query_embed(self, texts: list[str]) -> Any:
        for _ in texts:
            yield _FakeSparseEmbedding([1, 2, 3], [0.5, 0.3, 0.2])


async def test_dense_adapter_calls_model_with_all_texts() -> None:
    adapter = AirouterDenseEmbedder(_FakeDenseModel())
    out = await adapter.embed(["hi", "hello"])
    assert out == [[2.0, 0.5, 0.25], [5.0, 0.5, 0.25]]


async def test_sparse_adapter_converts_to_sparse_vector() -> None:
    adapter = FastembedSparseEncoder(_FakeSparseModel())
    out = await adapter.encode(["anything"])
    assert len(out) == 1
    sv = out[0]
    assert isinstance(sv, SparseVector)
    assert sv.indices == (1, 2, 3)
    assert sv.values == (0.5, 0.3, 0.2)


async def test_qdrant_searcher_dense_roundtrip() -> None:
    client = QdrantClient(":memory:")
    client.create_collection(
        "t",
        vectors_config={
            "dense": qdrant_models.VectorParams(size=3, distance=qdrant_models.Distance.COSINE)
        },
        sparse_vectors_config={"sparse": qdrant_models.SparseVectorParams()},
    )
    client.upsert(
        "t",
        points=[
            qdrant_models.PointStruct(
                id="11111111-1111-1111-1111-111111111111",
                vector={
                    "dense": [1.0, 0.0, 0.0],
                    "sparse": qdrant_models.SparseVector(indices=[1, 2], values=[0.5, 0.5]),
                },
                payload={"doc_id": "d1", "text": "t1"},
            ),
            qdrant_models.PointStruct(
                id="22222222-2222-2222-2222-222222222222",
                vector={
                    "dense": [0.0, 1.0, 0.0],
                    "sparse": qdrant_models.SparseVector(indices=[3, 4], values=[0.7, 0.3]),
                },
                payload={"doc_id": "d2", "text": "t2"},
            ),
        ],
    )
    searcher = QdrantSearcher(client)
    hits = await searcher.search("t", "dense", [1.0, 0.0, 0.0], limit=1)
    assert len(hits) == 1
    assert hits[0].chunk_id == "11111111-1111-1111-1111-111111111111"
    assert hits[0].payload["doc_id"] == "d1"
    assert hits[0].source_collection == "t"
    assert hits[0].score > 0


async def test_qdrant_searcher_sparse_roundtrip() -> None:
    client = QdrantClient(":memory:")
    client.create_collection(
        "t",
        vectors_config={
            "dense": qdrant_models.VectorParams(size=3, distance=qdrant_models.Distance.COSINE)
        },
        sparse_vectors_config={"sparse": qdrant_models.SparseVectorParams()},
    )
    client.upsert(
        "t",
        points=[
            qdrant_models.PointStruct(
                id="11111111-1111-1111-1111-111111111111",
                vector={
                    "dense": [1.0, 0.0, 0.0],
                    "sparse": qdrant_models.SparseVector(indices=[1, 2], values=[0.5, 0.5]),
                },
                payload={"doc_id": "d1"},
            ),
            qdrant_models.PointStruct(
                id="22222222-2222-2222-2222-222222222222",
                vector={
                    "dense": [0.0, 1.0, 0.0],
                    "sparse": qdrant_models.SparseVector(indices=[3, 4], values=[0.7, 0.3]),
                },
                payload={"doc_id": "d2"},
            ),
        ],
    )
    searcher = QdrantSearcher(client)
    hits = await searcher.search("t", "sparse", SparseVector(indices=(3,), values=(1.0,)), limit=1)
    assert len(hits) == 1
    assert hits[0].chunk_id == "22222222-2222-2222-2222-222222222222"


async def test_qdrant_searcher_unwraps_llamaindex_node_content() -> None:
    client = QdrantClient(":memory:")
    client.create_collection(
        "t",
        vectors_config={
            "dense": qdrant_models.VectorParams(size=3, distance=qdrant_models.Distance.COSINE)
        },
        sparse_vectors_config={"sparse": qdrant_models.SparseVectorParams()},
    )
    node_content = json.dumps({"text": "the real passage", "metadata": {}})
    client.upsert(
        "t",
        points=[
            qdrant_models.PointStruct(
                id="11111111-1111-1111-1111-111111111111",
                vector={
                    "dense": [1.0, 0.0, 0.0],
                    "sparse": qdrant_models.SparseVector(indices=[1], values=[1.0]),
                },
                payload={
                    "_node_content": node_content,
                    "_node_type": "TextNode",
                    "doc_id": "d1",
                    "raw_text": "the raw passage",
                },
            )
        ],
    )
    searcher = QdrantSearcher(client)
    hits = await searcher.search("t", "dense", [1.0, 0.0, 0.0], limit=1)
    assert hits[0].payload["text"] == "the real passage"
    assert hits[0].payload["raw_text"] == "the raw passage"
    assert hits[0].payload["doc_id"] == "d1"


async def test_qdrant_searcher_prefers_node_content_metadata_over_reserved() -> None:
    """LlamaIndex reserves doc_id with 'None' string; our real doc_id lives
    inside _node_content.metadata and must override it."""
    client = QdrantClient(":memory:")
    client.create_collection(
        "t",
        vectors_config={
            "dense": qdrant_models.VectorParams(size=3, distance=qdrant_models.Distance.COSINE)
        },
        sparse_vectors_config={"sparse": qdrant_models.SparseVectorParams()},
    )
    node_content = json.dumps(
        {
            "text": "the real passage",
            "metadata": {
                "doc_id": "201149900",
                "doc_type": "help_page",
                "source": "amazon_in",
                "raw_text": "the raw passage",
                "title": "Returns FAQ",
                "heading_path": ["Returns", "1. What can I return?"],
                "authority_level": "house_policy",
                "language": "en",
            },
        }
    )
    client.upsert(
        "t",
        points=[
            qdrant_models.PointStruct(
                id="11111111-1111-1111-1111-111111111111",
                vector={
                    "dense": [1.0, 0.0, 0.0],
                    "sparse": qdrant_models.SparseVector(indices=[1], values=[1.0]),
                },
                payload={
                    "_node_content": node_content,
                    "_node_type": "TextNode",
                    "doc_id": "None",
                    "ref_doc_id": "None",
                    "document_id": "None",
                },
            )
        ],
    )
    searcher = QdrantSearcher(client)
    hits = await searcher.search("t", "dense", [1.0, 0.0, 0.0], limit=1)
    p = hits[0].payload
    assert p["doc_id"] == "201149900"
    assert p["text"] == "the real passage"
    assert p["doc_type"] == "help_page"
    assert p["raw_text"] == "the raw passage"
