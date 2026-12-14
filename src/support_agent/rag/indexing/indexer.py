from dataclasses import dataclass
from typing import Any

from llama_index.core.schema import BaseNode
from llama_index.vector_stores.qdrant import QdrantVectorStore

from ..cache import EmbeddingCache
from ..chunking.base import Chunk
from .nodes import chunk_to_node


@dataclass
class IndexStats:
    strategy: str
    total_chunks: int
    cache_hits: int
    cache_misses: int
    indexed: int


def index_strategy(
    strategy: str,
    *,
    chunks: list[Chunk],
    embed_model: Any,
    embed_cache: EmbeddingCache,
    vector_store: QdrantVectorStore,
) -> IndexStats:
    if not chunks:
        return IndexStats(strategy, 0, 0, 0, 0)

    nodes: list[BaseNode] = [chunk_to_node(c) for c in chunks]
    texts = [c.embed_text for c in chunks]

    embeddings = embed_cache.get_or_embed(embed_model, texts)
    for node, emb in zip(nodes, embeddings, strict=True):
        node.embedding = emb

    vector_store.add(nodes)

    return IndexStats(
        strategy=strategy,
        total_chunks=len(chunks),
        cache_hits=embed_cache.hits,
        cache_misses=embed_cache.misses,
        indexed=len(nodes),
    )
