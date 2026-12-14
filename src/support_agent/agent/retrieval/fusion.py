from __future__ import annotations

from collections.abc import Iterable, Sequence

type RankedList = Sequence[tuple[str, float]]


def reciprocal_rank_fusion(
    ranked_lists: Iterable[RankedList],
    *,
    k: int = 60,
) -> list[tuple[str, float]]:
    """Fuse any number of ranked lists with RRF.

    Dedupe is by chunk_id (first element of each tuple). When a chunk
    appears in multiple lists, its fused score is the sum of
    1/(k+rank) across every list that contains it. Within a single list,
    only the first occurrence of a chunk_id contributes (see module docstring).

    Returns chunk_ids sorted by fused score descending. Ties are broken
    by chunk_id ascending for determinism. The source score is not returned —
    callers wanting it keep their own per-list lookup.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        seen: set[str] = set()
        for rank, (chunk_id, _score) in enumerate(ranked, start=1):
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


def fuse_per_query(
    dense: RankedList,
    sparse: RankedList,
    *extra: RankedList,
    k: int = 60,
) -> list[tuple[str, float]]:
    """Flat RRF over one query's ranked lists (dense, sparse, extra collections)."""
    return reciprocal_rank_fusion((dense, sparse, *extra), k=k)


def fuse_cross_query(
    per_query_lists: Iterable[RankedList],
    *,
    k: int = 60,
) -> list[tuple[str, float]]:
    """Fuse N per-query ranked lists (cross-query RRF, per Step 2a.5).

    A chunk present in more than one query's fused list gets a sum of
    1/(k+rank) across those queries — the consensus boost that makes
    multi-query retrieval beat firing N sequential retrieves.

    N=1 is valid and returns the single list's fused order unchanged
    (a single-element RRF re-scores but preserves order because every
    rank maps to a strictly decreasing score).
    """
    return reciprocal_rank_fusion(per_query_lists, k=k)


def apply_query_quota(
    fused: Sequence[tuple[str, float]],
    *,
    quota: int,
) -> tuple[list[tuple[str, float]], bool]:
    """Truncate a per-query fused list to `quota`. Return (kept, truncated).

    `truncated` is True iff len(fused) > quota. A list exactly at the
    quota is NOT truncated — Step 2d's semantics.

    Used in service.py after per-query fusion and before cross-query
    fusion, to enforce the k=6/4/3 per-query caps from Step 2a.
    """
    if quota < 1:
        raise ValueError("quota must be >= 1")
    truncated = len(fused) > quota
    return list(fused[:quota]), truncated
