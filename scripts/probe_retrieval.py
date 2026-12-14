"""Run 20 questions through the unfiltered retriever and report the source mix."""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import datetime
from pathlib import Path

from support_agent.agent.retrieval.bootstrap import build_retriever
from support_agent.core.config import get_settings

# (group, queries). Multi-query entries have more than one string.
QUESTIONS: list[tuple[str, list[str]]] = [
    ("store", ["how many days do I have to return an item"]),
    ("store", ["what items cannot be returned"]),
    ("store", ["how do I cancel my order"]),
    ("store", ["can I cancel an order after it has shipped"]),
    ("store", ["how do I track my order"]),
    ("store", ["my package has not arrived yet"]),
    ("store", ["how long does a refund take"]),
    ("store", ["what payment methods are accepted"]),
    ("store", ["my payment failed but money was deducted"]),
    ("store", ["how do I change my delivery address"]),
    ("store", ["how do I reset my account password"]),
    ("store", ["I received a damaged item, what should I do"]),
    ("store", ["I received the wrong item"]),
    ("store", ["how do I contact customer service"]),
    ("store", ["how does cash on delivery work"]),
    ("multi", ["return policy", "how do I cancel my order"]),
    ("multi", ["refund timeline", "delivery tracking"]),
    ("legal", ["what are my consumer rights if the seller refuses a refund"]),
    ("legal", ["what is the penalty for a misleading advertisement"]),
    ("negative", ["what is the weather today"]),
]

TOP_N = 5
STATUTE_SOURCES = {"open_law_act", "open_law_rbi"}


async def main(top_n: int, out_dir: Path) -> None:
    retriever = build_retriever(get_settings())
    records: list[dict] = []

    for i, (group, queries) in enumerate(QUESTIONS, start=1):
        bundle = await retriever.search(queries)
        top = bundle.chunks[:top_n]
        print(f"\n[{i:02d}] ({group}) {queries}  status={bundle.status}  {bundle.latency_ms}ms")
        for c in top:
            leaf = c.heading_path[-1] if c.heading_path else ""
            snippet = c.raw_text[:70].replace("\n", " ")
            print(f"  {c.rank}. {c.score:.4f}  {c.source:<13} {c.doc_id}  {leaf[:40]} | {snippet}")
        records.append(
            {
                "group": group,
                "queries": queries,
                "status": bundle.status,
                "latency_ms": bundle.latency_ms,
                "top": [
                    {
                        "rank": c.rank,
                        "score": c.score,
                        "source": c.source,
                        "doc_id": c.doc_id,
                        "title": c.title,
                        "heading_path": list(c.heading_path),
                        "raw_text": c.raw_text,
                        "matched_query_indices": list(c.matched_query_indices),
                    }
                    for c in top
                ],
            }
        )

    print("\n" + "=" * 60)
    print("source mix in top results")
    print(f"{'group':<10}{'questions':>10}{'statute/top':>14}{'pollution':>12}")
    for group in ("store", "multi", "legal", "negative"):
        rows = [r for r in records if r["group"] == group]
        if not rows:
            continue
        total = sum(len(r["top"]) for r in rows)
        statute = sum(1 for r in rows for c in r["top"] if c["source"] in STATUTE_SOURCES)
        rate = statute / total if total else 0.0
        print(f"{group:<10}{len(rows):>10}{f'{statute}/{total}':>14}{rate:>11.0%}")

    latencies = sorted(r["latency_ms"] for r in records)
    print(f"\nlatency p50={latencies[len(latencies) // 2]}ms  max={latencies[-1]}ms")

    await asyncio.to_thread(out_dir.mkdir, parents=True, exist_ok=True)
    out = out_dir / f"probe_{datetime.now():%Y%m%d_%H%M%S}.json"
    contents = json.dumps(records, indent=2, ensure_ascii=False)
    await asyncio.to_thread(out.write_text, contents, encoding="utf-8")
    print(f"full results: {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=TOP_N)
    ap.add_argument("--out", type=Path, default=Path("data/eval/probe"))
    args = ap.parse_args()
    asyncio.run(main(args.top, args.out))
