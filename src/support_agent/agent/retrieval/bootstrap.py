"""Wire real adapters into RagRetriever from Settings."""

from __future__ import annotations

from fastembed import SparseTextEmbedding

from support_agent.agent.retrieval.adapters import (
    AirouterDenseEmbedder,
    FastembedSparseEncoder,
    QdrantSearcher,
)
from support_agent.agent.retrieval.config import RetrievalConfig
from support_agent.agent.retrieval.service import RagRetriever
from support_agent.core.config import Settings
from support_agent.rag.indexing.embedder import build_embed_model
from support_agent.rag.indexing.schema import collection_name
from support_agent.rag.indexing.store import build_qdrant_client


def build_retriever(
    settings: Settings,
    *,
    extra_collections: tuple[str, ...] = (),
) -> RagRetriever:
    config = RetrievalConfig(
        collection=collection_name(settings.embed_model_id, "structural"),
        extra_collections=extra_collections,
    )
    return RagRetriever(
        embedder=AirouterDenseEmbedder(build_embed_model(settings)),
        encoder=FastembedSparseEncoder(SparseTextEmbedding("Qdrant/bm25")),
        searcher=QdrantSearcher(build_qdrant_client(settings)),
        config=config,
    )
