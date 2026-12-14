from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from qdrant_client import QdrantClient

from support_agent.agent.retrieval.adapters import _extract_node_text
from support_agent.core.config import get_settings
from support_agent.rag.indexing.schema import collection_name

MIN_TOKENS = 80
MIN_COSINE = 0.35
MAX_COSINE = 0.85
SEED = 42
BACKUP_MULT = 2
REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = REPO_ROOT / "datasets" / "synthetic" / "retriever" / "_candidate_groups.jsonl"

TOPIC_KEYWORDS: dict[str, set[str]] = {
    "returns": {"return", "replace", "replacement", "non-returnable", "refund"},
    "cancellation": {"cancel", "cancellation", "modify", "before shipping"},
    "addresses": {"address", "delivery", "pin", "pincode", "location"},
    "payments": {"payment", "upi", "pay on delivery", "cod", "card", "wallet"},
    "consumer_rights": {
        "consumer",
        "defect",
        "deficiency",
        "complaint",
        "commission",
        "liability",
    },
}

STOPWORDS: set[str] = {
    "about",
    "above",
    "after",
    "again",
    "against",
    "being",
    "below",
    "between",
    "could",
    "during",
    "every",
    "first",
    "found",
    "from",
    "have",
    "having",
    "other",
    "shall",
    "should",
    "since",
    "their",
    "there",
    "these",
    "those",
    "through",
    "under",
    "until",
    "where",
    "which",
    "while",
    "within",
    "without",
    "would",
}

BUCKET_TARGETS = {"B1": 12, "B2": 10, "B3": 12, "B4": 8, "B5": 8}


# -------- loading ---------------------------------------------------------


def load_chunks(client: QdrantClient, collections: list[str]) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for coll in collections:
        offset = None
        while True:
            points, next_offset = client.scroll(
                collection_name=coll,
                limit=256,
                with_payload=True,
                with_vectors=["dense"],
                offset=offset,
            )
            for pt in points:
                payload = _extract_node_text(dict(pt.payload or {}))
                tokens = len(str(payload.get("raw_text", "")).split())
                if tokens < MIN_TOKENS:
                    continue
                raw_vec = pt.vector
                if isinstance(raw_vec, dict):
                    dense_vec = raw_vec.get("dense")
                else:
                    dense_vec = raw_vec
                if not dense_vec:
                    continue
                chunks.append(
                    {
                        "chunk_id": str(pt.id),
                        "collection": coll,
                        "doc_id": payload.get("doc_id"),
                        "doc_type": payload.get("doc_type"),
                        "authority_level": payload.get("authority_level"),
                        "topic": payload.get("topic"),
                        "language": payload.get("language", "en"),
                        "raw_text": str(payload.get("raw_text", "")),
                        "heading_path": list(payload.get("heading_path", [])),
                        "prev_chunk_id": payload.get("prev_chunk_id"),
                        "next_chunk_id": payload.get("next_chunk_id"),
                        "vector": dense_vec,
                        "tokens": tokens,
                    }
                )
            if next_offset is None:
                break
            offset = next_offset
    return chunks


# -------- math -------------------------------------------------------------


def cosine(a: list[float], b: list[float]) -> float:
    va, vb = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb)) + 1e-12
    return float(np.dot(va, vb) / denom)


def is_band_ok(group: list[dict[str, Any]]) -> bool:
    for i in range(len(group)):
        for j in range(i + 1, len(group)):
            c = cosine(group[i]["vector"], group[j]["vector"])
            if not (MIN_COSINE <= c < MAX_COSINE):
                return False
    return True


# -------- helpers ----------------------------------------------------------


def _effective_topics(c: dict[str, Any], *, min_hits: int = 2) -> set[str]:
    text = (c["raw_text"] + " " + " ".join(c["heading_path"])).lower()
    return {
        t for t, kws in TOPIC_KEYWORDS.items() if sum(1 for kw in kws if kw in text) >= min_hits
    }


def _content_tokens(c: dict[str, Any]) -> set[str]:
    text = (c["raw_text"] + " " + " ".join(c["heading_path"])).lower()
    return set(re.findall(r"[a-z]{5,}", text)) - STOPWORDS


def has_content_overlap(group: list[dict[str, Any]], *, min_shared: int = 2) -> bool:
    sets = [_content_tokens(c) for c in group]
    for i, s in enumerate(sets):
        others = [sets[j] for j in range(len(sets)) if j != i]
        if not any(len(s & o) >= min_shared for o in others):
            return False
    return True


def _adjacent(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return (
        b["chunk_id"] == a["prev_chunk_id"]
        or b["chunk_id"] == a["next_chunk_id"]
        or a["chunk_id"] == b["prev_chunk_id"]
        or a["chunk_id"] == b["next_chunk_id"]
    )


def _pick_from_sources(
    sources: list[tuple[list[dict[str, Any]], int]],
    rng: random.Random,
) -> list[dict[str, Any]] | None:
    picked: list[dict[str, Any]] = []
    used_doc_ids: set[str | None] = set()
    used_chunk_ids: set[str] = set()
    for source, n in sources:
        if n <= 0:
            continue
        shuffled = source.copy()
        rng.shuffle(shuffled)
        got = 0
        for c in shuffled:
            if got >= n:
                break
            if c["chunk_id"] in used_chunk_ids or c["doc_id"] in used_doc_ids:
                continue
            if not is_band_ok(picked + [c]):
                continue
            picked.append(c)
            used_doc_ids.add(c["doc_id"])
            used_chunk_ids.add(c["chunk_id"])
            got += 1
        if got < n:
            return None
    return picked


# -------- builders ---------------------------------------------------------


def build_b1(chunks: list[dict[str, Any]], rng: random.Random, count: int) -> list[dict[str, Any]]:
    by_doc: dict[str | None, list[dict[str, Any]]] = defaultdict(list)
    for c in chunks:
        if c["doc_id"]:
            by_doc[c["doc_id"]].append(c)
    doc_ids = list(by_doc.keys())
    rng.shuffle(doc_ids)
    groups: list[dict[str, Any]] = []
    target = count * BACKUP_MULT
    for doc_id in doc_ids:
        if len(groups) >= target:
            break
        best = max(by_doc[doc_id], key=lambda c: c["tokens"])
        groups.append({"bucket": "B1", "strategy": "single", "chunks": [best]})
    return groups


def build_b2(chunks: list[dict[str, Any]], rng: random.Random, count: int) -> list[dict[str, Any]]:
    by_doc: dict[str | None, list[dict[str, Any]]] = defaultdict(list)
    for c in chunks:
        if c["doc_id"]:
            by_doc[c["doc_id"]].append(c)
    doc_ids = [d for d, cs in by_doc.items() if len(cs) >= 2]
    rng.shuffle(doc_ids)
    groups: list[dict[str, Any]] = []
    target = count * BACKUP_MULT
    for doc_id in doc_ids:
        if len(groups) >= target:
            break
        doc_chunks = by_doc[doc_id]
        used_in_doc: set[str] = set()
        for i, c1 in enumerate(doc_chunks):
            if len(groups) >= target:
                break
            if c1["chunk_id"] in used_in_doc:
                continue
            for c2 in doc_chunks[i + 1 :]:
                if c2["chunk_id"] in used_in_doc:
                    continue
                if _adjacent(c1, c2):
                    continue
                if not is_band_ok([c1, c2]):
                    continue
                if not has_content_overlap([c1, c2]):
                    continue
                groups.append(
                    {
                        "bucket": "B2",
                        "strategy": "same_doc_non_adjacent",
                        "chunks": [c1, c2],
                    }
                )
                used_in_doc.update({c1["chunk_id"], c2["chunk_id"]})
                break
    return groups


def build_b3(chunks: list[dict[str, Any]], rng: random.Random, count: int) -> list[dict[str, Any]]:
    half = count // 2
    same_doc = build_b2(chunks, rng, half)
    same_doc = [
        {"bucket": "B3", "strategy": "same_doc_non_adjacent", "chunks": g["chunks"]}
        for g in same_doc
    ]
    target_same = half * BACKUP_MULT
    same_doc = same_doc[:target_same]

    house = [c for c in chunks if c["authority_level"] == "house_policy"]
    law = [c for c in chunks if c["authority_level"] == "law_regulation"]
    cross_auth: list[dict[str, Any]] = []
    target_cross = (count - half) * BACKUP_MULT
    attempts = 0
    max_attempts = target_cross * 30
    while len(cross_auth) < target_cross and attempts < max_attempts:
        attempts += 1
        picked = _pick_from_sources([(house, 1), (law, 2)], rng)
        if picked is not None:
            cross_auth.append(
                {
                    "bucket": "B3",
                    "strategy": "cross_authority_3",
                    "chunks": picked,
                }
            )
    return same_doc + cross_auth


def build_b4(chunks: list[dict[str, Any]], rng: random.Random, count: int) -> list[dict[str, Any]]:
    by_topic: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in chunks:
        for t in _effective_topics(c, min_hits=2):
            by_topic[t].append(c)
    groups: list[dict[str, Any]] = []
    target = count * BACKUP_MULT
    topics = list(by_topic.keys())
    rng.shuffle(topics)
    for topic in topics:
        if len(groups) >= target:
            break
        topic_chunks = by_topic[topic]
        if len(topic_chunks) < 2:
            continue
        by_doc: dict[str | None, list[dict[str, Any]]] = defaultdict(list)
        for c in topic_chunks:
            if c["doc_id"]:
                by_doc[c["doc_id"]].append(c)
        if len(by_doc) < 2:
            continue
        size = rng.randint(2, min(4, len(by_doc)))
        doc_ids = list(by_doc.keys())
        rng.shuffle(doc_ids)
        picked: list[dict[str, Any]] = []
        for doc_id in doc_ids:
            if len(picked) >= size:
                break
            candidates = by_doc[doc_id].copy()
            rng.shuffle(candidates)
            for candidate in candidates:
                if is_band_ok(picked + [candidate]):
                    picked.append(candidate)
                    break
        if len(picked) >= 2:
            groups.append(
                {
                    "bucket": "B4",
                    "strategy": "cross_doc_same_topic",
                    "topic": topic,
                    "chunks": picked,
                }
            )
    return groups


def build_b5(chunks: list[dict[str, Any]], rng: random.Random, count: int) -> list[dict[str, Any]]:
    by_topic: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: {"house": [], "law": []}
    )
    for c in chunks:
        effective = _effective_topics(c, min_hits=2)
        if not effective:
            continue
        for t in effective:
            if c["authority_level"] == "house_policy":
                by_topic[t]["house"].append(c)
            elif c["authority_level"] == "law_regulation":
                by_topic[t]["law"].append(c)

    groups: list[dict[str, Any]] = []
    target = count * BACKUP_MULT
    topics = list(by_topic.keys())
    rng.shuffle(topics)
    for topic in topics:
        if len(groups) >= target:
            break
        house = by_topic[topic]["house"]
        law = by_topic[topic]["law"]
        if len(house) < 2 or not law:
            continue
        size = rng.randint(4, 5)
        n_house = min(size - 1, len(house))
        n_law = min(size - n_house, len(law))
        if n_house + n_law < 4:
            continue
        picked = _pick_from_sources([(house, n_house), (law, n_law)], rng)
        if picked is None or len(picked) < 4:
            continue
        groups.append(
            {
                "bucket": "B5",
                "strategy": "cross_doc_cross_authority",
                "topic": topic,
                "chunks": picked,
            }
        )
    return groups


# -------- main -------------------------------------------------------------


def main() -> None:
    settings = get_settings()
    client = QdrantClient(url=settings.qdrant_url)
    collections = [
        collection_name(settings.embed_model_id, "structural"),
        collection_name(settings.embed_model_id, "statute"),
    ]
    print(f"Loading chunks from {collections}...")
    chunks = load_chunks(client, collections)
    print(f"Loaded {len(chunks)} chunks after {MIN_TOKENS}-token floor")

    rng = random.Random(SEED)
    bucket_groups = {
        "B1": build_b1(chunks, rng, BUCKET_TARGETS["B1"]),
        "B2": build_b2(chunks, rng, BUCKET_TARGETS["B2"]),
        "B3": build_b3(chunks, rng, BUCKET_TARGETS["B3"]),
        "B4": build_b4(chunks, rng, BUCKET_TARGETS["B4"]),
        "B5": build_b5(chunks, rng, BUCKET_TARGETS["B5"]),
    }

    print("\nGroup counts (target = cases x BACKUP_MULT=2):")
    short = False
    for name, groups in bucket_groups.items():
        target = BUCKET_TARGETS[name] * BACKUP_MULT
        status = "OK" if len(groups) >= target else "SHORT"
        if status == "SHORT":
            short = True
        print(f"  {name}: {len(groups):>2} / {target}   [{status}]")
    if short:
        print(
            "\nWARNING: one or more buckets are short. "
            "Generating from available groups, but expect fewer cases than target."
        )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with OUTPUT.open("w", encoding="utf-8") as f:
        for bucket_name in ("B1", "B2", "B3", "B4", "B5"):
            for idx, g in enumerate(bucket_groups[bucket_name], start=1):
                record = {
                    "group_id": f"grp_{bucket_name.lower()}_{idx:03d}",
                    "bucket": g["bucket"],
                    "strategy": g["strategy"],
                    "topic": g.get("topic"),
                    "chunks": [
                        {
                            "chunk_id": c["chunk_id"],
                            "doc_id": c["doc_id"],
                            "doc_type": c["doc_type"],
                            "authority_level": c["authority_level"],
                            "topic": c["topic"],
                            "language": c["language"],
                            "heading_path": c["heading_path"],
                            "tokens": c["tokens"],
                            "raw_text": c["raw_text"],
                        }
                        for c in g["chunks"]
                    ],
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                written += 1

    print(f"\nWrote {written} groups to {OUTPUT}")

    print("\n--- Sample preview ---")
    for name in ("B1", "B2", "B3", "B4", "B5"):
        if not bucket_groups[name]:
            print(f"\n[{name}] (no groups generated)")
            continue
        g = bucket_groups[name][0]
        print(f"\n[{name}] strategy={g['strategy']}  chunks={len(g['chunks'])}")
        for c in g["chunks"]:
            heading = " > ".join(c["heading_path"])
            preview = c["raw_text"][:90].replace("\n", " ")
            print(
                f"  - {c['doc_id']} ({c['doc_type']}/{c['authority_level']})"
                f"  topic={c['topic']}  tokens={c['tokens']}"
            )
            print(f"    heading: {heading}")
            print(f"    preview: {preview!r}")


if __name__ == "__main__":
    main()
