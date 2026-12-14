"""Real adapters for the three retrieval collaborator protocols."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterable
from typing import Any, Protocol

from qdrant_client import QdrantClient
from qdrant_client import models as qdrant_models

from support_agent.agent.retrieval.types import SearchHit, SparseVector


class _DenseModelLike(Protocol):
    def get_text_embedding_batch(self, texts: list[str], **kwargs: Any) -> list[list[float]]: ...


class _SparseModelLike(Protocol):
    def query_embed(self, query: str | Iterable[str], **kwargs: Any) -> Iterable[Any]: ...


def _extract_node_text(payload: dict[str, Any]) -> dict[str, Any]:
    """Unwrap LlamaIndex payload: pull text + metadata out of _node_content.

    LlamaIndex reserves top-level fields (doc_id, ref_doc_id, document_id)
    with "None" string placeholders. Our real metadata lives inside
    _node_content.metadata. Merge it last so our fields win.
    """
    if "text" in payload and "_node_content" not in payload:
        return payload
    node_content = payload.get("_node_content")
    if not isinstance(node_content, str):
        return payload
    try:
        node = json.loads(node_content)
    except (json.JSONDecodeError, TypeError):
        return payload
    if not isinstance(node, dict):
        return payload
    merged = dict(payload)
    text = node.get("text")
    if isinstance(text, str) and "text" not in merged:
        merged["text"] = text
    metadata = node.get("metadata")
    if isinstance(metadata, dict):
        merged.update(metadata)
    return merged


class AirouterDenseEmbedder:
    def __init__(self, model: _DenseModelLike) -> None:
        self._model = model

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._model.get_text_embedding_batch, texts)


class FastembedSparseEncoder:
    """BM25 query encoder via fastembed's query_embed path."""

    def __init__(self, model: _SparseModelLike) -> None:
        self._model = model

    async def encode(self, texts: list[str]) -> list[SparseVector]:
        def _run() -> list[SparseVector]:
            return [
                SparseVector(
                    indices=tuple(e.indices.tolist()),
                    values=tuple(e.values.tolist()),
                )
                for e in self._model.query_embed(texts)
            ]

        return await asyncio.to_thread(_run)


class QdrantSearcher:
    """Direct query_points; bypasses LlamaIndex's hybrid query path."""

    def __init__(self, client: QdrantClient) -> None:
        self._client = client

    async def search(
        self,
        collection: str,
        vector_name: str,
        vector: list[float] | SparseVector,
        *,
        limit: int,
    ) -> list[SearchHit]:
        def _run() -> list[SearchHit]:
            query = (
                list(vector)
                if isinstance(vector, list)
                else qdrant_models.SparseVector(
                    indices=list(vector.indices), values=list(vector.values)
                )
            )
            resp = self._client.query_points(
                collection_name=collection,
                query=query,
                using=vector_name,
                limit=limit,
                with_payload=True,
            )
            return [
                SearchHit(
                    chunk_id=str(p.id),
                    score=float(p.score),
                    source_collection=collection,
                    payload=_extract_node_text(dict(p.payload or {})),
                )
                for p in resp.points
            ]

        return await asyncio.to_thread(_run)
