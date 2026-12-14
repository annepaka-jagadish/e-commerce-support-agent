"""Per-step timing and dense/sparse health check for the retriever."""

from __future__ import annotations

import argparse
import time
import traceback
from typing import Any

from fastembed import SparseTextEmbedding
from qdrant_client import models as qm

from support_agent.agent.retrieval.adapters import _extract_node_text
from support_agent.core.config import get_settings
from support_agent.rag.indexing.embedder import build_embed_model
from support_agent.rag.indexing.schema import collection_name
from support_agent.rag.indexing.store import build_qdrant_client

QUERIES = [
    "how many days do I have to return an item",
    "what items cannot be returned",
    "how do I cancel my order",
    "how do I track my order",
    "can I cancel an order after it has shipped",
    "how do I change my delivery address",
]


def ms(t0: float) -> int:
    return int((time.perf_counter() - t0) * 1000)


def label(payload: dict[str, Any]) -> str:
    p = _extract_node_text(payload)
    return f"{p.get('source', '?')}/{p.get('doc_id', '?')}"


def show_collection(client: Any, name: str) -> None:
    info = client.get_collection(name)
    print(f"collection {name}: points={info.points_count}")
    print(f"  dense  config : {info.config.params.vectors}")
    print(f"  sparse config : {info.config.params.sparse_vectors}")
    pts, _ = client.scroll(name, limit=1, with_vectors=True, with_payload=True)
    if pts:
        vec = pts[0].vector
        print(f"  sample point vector keys: {list(vec) if isinstance(vec, dict) else type(vec)}")
        if isinstance(vec, dict) and "sparse" in vec:
            sp = vec["sparse"]
            print(
                f"  sample stored sparse: {len(sp.indices)} indices, "
                f"first={sp.indices[:5]} values="
                f"{[round(v, 3) for v in sp.values[:5]]}"
            )


def search(
    client: Any, col: str, using: str, query: Any, limit: int
) -> tuple[list[Any], int, str | None]:
    t0 = time.perf_counter()
    try:
        resp = client.query_points(
            collection_name=col, query=query, using=using, limit=limit, with_payload=True
        )
        return list(resp.points), ms(t0), None
    except Exception as e:
        return [], ms(t0), f"{type(e).__name__}: {e}"


def main(repeat: int, depth: int) -> None:
    s = get_settings()
    client = build_qdrant_client(s)
    embed_model = build_embed_model(s)
    t0 = time.perf_counter()
    sparse_model = SparseTextEmbedding("Qdrant/bm25")
    print(f"sparse model load: {ms(t0)}ms\n")

    structural = collection_name(s.embed_model_id, "structural")
    statute = collection_name(s.embed_model_id, "statute")
    show_collection(client, structural)
    show_collection(client, statute)

    for q in QUERIES:
        print("\n" + "=" * 70)
        print(f"query: {q}")

        dense = None
        for i in range(repeat):
            t0 = time.perf_counter()
            try:
                dense = embed_model.get_text_embedding_batch([q])[0]
                print(f"  embed run {i + 1}: {ms(t0)}ms dim={len(dense)}")
            except Exception:
                print(f"  embed run {i + 1}: FAILED after {ms(t0)}ms")
                traceback.print_exc()

        t0 = time.perf_counter()
        sp = next(iter(sparse_model.query_embed([q])))
        sparse_q = qm.SparseVector(indices=sp.indices.tolist(), values=sp.values.tolist())
        print(
            f"  sparse encode: {ms(t0)}ms  tokens={len(sparse_q.indices)} "
            f"values={[round(v, 3) for v in sparse_q.values[:5]]}"
        )

        results: dict[tuple[str, str], list[Any]] = {}
        for col in (structural, statute):
            for using in ("dense", "sparse"):
                query = dense if using == "dense" else sparse_q
                if query is None:
                    print(f"  {col[-10:]:>10} {using:<6} skipped (no dense vector)")
                    continue
                pts, took, err = search(client, col, using, query, depth)
                results[(col, using)] = pts
                top = ", ".join(f"{label(p.payload or {})}@{p.score:.3f}" for p in pts[:3])
                status = f"ERROR {err}" if err else f"hits={len(pts)}"
                print(f"  {col[-10:]:>10} {using:<6} {took:>5}ms {status}  {top}")

        d = results.get((structural, "dense"), [])
        sp_hits = results.get((structural, "sparse"), [])
        d_ids = {str(p.id) for p in d}
        s_ids = {str(p.id) for p in sp_hits}
        print(f"  structural dense/sparse top-{depth} overlap: {len(d_ids & s_ids)}")

        if d:
            pid = d[0].id
            got = client.retrieve(structural, ids=[pid], with_vectors=True)
            vec = got[0].vector if got else None
            if isinstance(vec, dict) and "sparse" in vec:
                doc_idx = set(vec["sparse"].indices)
                common = doc_idx & set(sparse_q.indices)
                print(
                    f"  top dense hit stored sparse has {len(doc_idx)} indices; "
                    f"shared with query: {len(common)}"
                )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=2, help="embed calls per query, to catch stalls")
    ap.add_argument("--depth", type=int, default=10)
    a = ap.parse_args()
    main(a.repeat, a.depth)
