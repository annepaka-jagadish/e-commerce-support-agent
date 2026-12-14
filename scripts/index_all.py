"""Index chunked corpus into Qdrant via LlamaIndex. Idempotent by chunk_id."""

import argparse

from support_agent.core.config import get_settings
from support_agent.rag.cache import EmbeddingCache
from support_agent.rag.chunking.base import Chunk
from support_agent.rag.indexing import (
    build_embed_model,
    build_qdrant_client,
    build_vector_store,
    collection_name,
    index_strategy,
)
from support_agent.rag.paths import DATA_DIR


def load_chunks(strategy: str) -> list[Chunk]:
    root = DATA_DIR / "chunks" / strategy
    chunks: list[Chunk] = []
    for jsonl in sorted(root.rglob("*.jsonl")):
        with open(jsonl, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                chunks.append(Chunk.model_validate_json(line))
    return chunks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", choices=["structural", "fixed", "statute"], default="structural")
    ap.add_argument("--recreate", action="store_true", help="drop the collection first")
    args = ap.parse_args()

    settings = get_settings()
    collection = collection_name(settings.embed_model_id, args.strategy)

    chunks = load_chunks(args.strategy)
    if not chunks:
        print(f"No chunks found for strategy={args.strategy}")
        return
    print(f"Loaded {len(chunks)} chunks from data/chunks/{args.strategy}/")

    client = build_qdrant_client(settings)
    if args.recreate and client.collection_exists(collection):
        client.delete_collection(collection)
        print(f"Dropped existing collection: {collection}")

    vector_store = build_vector_store(collection, client=client, enable_hybrid=True)
    embed_model = build_embed_model(settings)
    embed_cache = EmbeddingCache(settings.embed_model_id)

    stats = index_strategy(
        args.strategy,
        chunks=chunks,
        embed_model=embed_model,
        embed_cache=embed_cache,
        vector_store=vector_store,
    )

    count = client.count(collection_name=collection).count
    print()
    print(f"collection: {collection}")
    print(f"chunks:     {stats.total_chunks}")
    print(f"cache hits: {stats.cache_hits}")
    print(f"cache miss: {stats.cache_misses}")
    print(f"indexed:    {stats.indexed}")
    print(f"in qdrant:  {count}")


if __name__ == "__main__":
    main()
