"""Dry-run by default; with --yes, keep only source=amazon_in."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client import models as qm

from support_agent.core.config import get_settings
from support_agent.rag.indexing.schema import collection_name
from support_agent.rag.indexing.store import build_qdrant_client

KEEP = "amazon_in"


def source_counts(client: QdrantClient, collection: str) -> Counter[str]:
    counts: Counter[str] = Counter()
    offset = None
    while True:
        points, offset = client.scroll(
            collection,
            limit=500,
            offset=offset,
            with_payload=["source"],
            with_vectors=False,
        )
        counts.update(str((p.payload or {}).get("source")) for p in points)
        if offset is None:
            break
    return counts


def show(client: QdrantClient, names: list[str]) -> None:
    for name in names:
        if client.collection_exists(name):
            print(f"  {name}: {dict(source_counts(client, name))}")
        else:
            print(f"  {name}: missing")


def main(apply: bool) -> None:
    settings = get_settings()
    client = build_qdrant_client(settings)
    structural = collection_name(settings.embed_model_id, "structural")
    statute = collection_name(settings.embed_model_id, "statute")

    cache = Path("data/embeddings")
    files = sum(1 for p in cache.rglob("*") if p.is_file()) if cache.exists() else 0
    print(f"embedding cache {cache}: exists={cache.exists()} files={files}")
    print("before:")
    show(client, [structural, statute])

    if not apply:
        print("\ndry run, nothing deleted. Re-run with --yes to apply.")
        return

    if client.collection_exists(statute):
        client.delete_collection(statute)
    client.delete(
        structural,
        points_selector=qm.FilterSelector(
            filter=qm.Filter(
                must_not=[qm.FieldCondition(key="source", match=qm.MatchValue(value=KEEP))]
            )
        ),
        wait=True,
    )
    print("\nafter:")
    show(client, [structural, statute])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--yes", action="store_true")
    main(ap.parse_args().yes)
