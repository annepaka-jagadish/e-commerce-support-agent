"""Sample a topic-balanced set of corpus chunks for writing the golden dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import UTC, datetime
from typing import Any

from evals.config import CHUNKS_DIR
from support_agent.agent.retrieval.adapters import _extract_node_text
from support_agent.core.config import get_settings
from support_agent.rag.indexing.schema import collection_name
from support_agent.rag.indexing.store import build_qdrant_client

QUOTAS = {
    "returns": 16,
    "payments": 11,
    "refunds": 10,
    "general": 8,
    "shipping": 8,
    "addresses": 7,
    "cancellation": 7,
    "orders": 6,
    "account": 6,
}
SKIP_HEADINGS = ("topics covered", "contents of this page", "table of contents")


def norm(text: str) -> str:
    return " ".join(text.lower().split())


def fetch_all(client: Any, collection: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    offset = None
    while True:
        points, offset = client.scroll(
            collection, limit=200, offset=offset, with_payload=True, with_vectors=False
        )
        for p in points:
            pl = _extract_node_text(dict(p.payload or {}))
            records.append(
                {
                    "chunk_id": str(p.id),
                    "doc_id": str(pl.get("doc_id", "")),
                    "source": pl.get("source"),
                    "topic": pl.get("topic"),
                    "doc_type": pl.get("doc_type"),
                    "title": pl.get("title", ""),
                    "heading_path": list(pl.get("heading_path") or []),
                    "source_url": pl.get("source_url", ""),
                    "raw_text": pl.get("raw_text", ""),
                }
            )
        if offset is None:
            return records


def is_eligible(r: dict[str, Any], lo: int, hi: int) -> bool:
    if r["source"] != "amazon_in" or r["topic"] not in QUOTAS:
        return False
    if not lo <= len(r["raw_text"]) <= hi:
        return False
    label = " ".join([r["title"], *r["heading_path"]]).lower()
    return not any(s in label for s in SKIP_HEADINGS)


def pick(
    pool: list[dict[str, Any]], quota: int, doc_cap: int, rng: random.Random
) -> list[dict[str, Any]]:
    pool = pool[:]
    rng.shuffle(pool)
    chosen: list[dict[str, Any]] = []
    per_doc: Counter[str] = Counter()
    for r in pool:
        if len(chosen) == quota:
            break
        if per_doc[r["doc_id"]] < doc_cap:
            chosen.append(r)
            per_doc[r["doc_id"]] += 1
    if len(chosen) < quota:
        taken = {r["chunk_id"] for r in chosen}
        for r in pool:
            if len(chosen) == quota:
                break
            if r["chunk_id"] not in taken:
                chosen.append(r)
    chosen.sort(key=lambda r: r["doc_id"])
    return chosen


def render(rec: dict[str, Any]) -> str:
    path = " > ".join(rec["heading_path"]).replace('"', "'")
    title = rec["title"].replace('"', "'")
    return (
        f'<chunk id="{rec["label"]}" topic="{rec["topic"]}" doc="{rec["doc_id"]}" '
        f'title="{title}" path="{path}">\n{rec["raw_text"].strip()}\n</chunk>\n'
    )


def main(args: argparse.Namespace) -> None:
    settings = get_settings()
    client = build_qdrant_client(settings)
    collection = collection_name(settings.embed_model_id, "structural")
    everything = fetch_all(client, collection)

    seen: set[str] = set()
    pools: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in everything:
        if not is_eligible(r, args.min_chars, args.max_chars):
            continue
        digest = hashlib.sha1(norm(r["raw_text"]).encode()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        pools[r["topic"]].append(r)

    rng = random.Random(args.seed)
    labelled: list[dict[str, Any]] = []
    n = 0
    for topic, quota in QUOTAS.items():
        for i, r in enumerate(pick(pools[topic], quota, args.doc_cap, rng)):
            n += 1
            labelled.append({"label": f"c{n:02d}", "part": i % args.parts + 1, **r})

    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    meta = {
        "created_at": datetime.now(UTC).isoformat(),
        "collection": collection,
        "points_total": len(everything),
        "seed": args.seed,
        "min_chars": args.min_chars,
        "max_chars": args.max_chars,
        "doc_cap": args.doc_cap,
        "parts": args.parts,
    }
    (CHUNKS_DIR / "chunks.json").write_text(
        json.dumps({"meta": meta, "chunks": labelled}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    for part in range(1, args.parts + 1):
        body = "\n".join(render(c) for c in labelled if c["part"] == part)
        (CHUNKS_DIR / f"chunks_for_llm_part{part}.md").write_text(body, encoding="utf-8")

    print(f"collection {collection}: {len(everything)} points, {len(seen)} eligible unique")
    print(f"{'topic':<14}{'eligible':>9}{'quota':>7}{'picked':>8}{'docs':>6}")
    for topic, quota in QUOTAS.items():
        got = [c for c in labelled if c["topic"] == topic]
        docs = len({c["doc_id"] for c in got})
        print(f"{topic:<14}{len(pools[topic]):>9}{quota:>7}{len(got):>8}{docs:>6}")
    chars = sum(len(c["raw_text"]) for c in labelled)
    print(f"\ntotal chunks: {len(labelled)}  chars: {chars}  ~tokens: {chars // 4}")
    for part in range(1, args.parts + 1):
        k = sum(1 for c in labelled if c["part"] == part)
        print(f"part {part}: {k} chunks -> {CHUNKS_DIR / f'chunks_for_llm_part{part}.md'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-chars", type=int, default=300)
    ap.add_argument("--max-chars", type=int, default=2500)
    ap.add_argument("--doc-cap", type=int, default=3)
    ap.add_argument("--parts", type=int, default=2)
    main(ap.parse_args())
