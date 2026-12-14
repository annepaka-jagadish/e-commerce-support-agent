"""RRF math — hand-computed expected values, no fakes, no I/O."""

from __future__ import annotations

import pytest

from support_agent.agent.retrieval.fusion import (
    apply_query_quota,
    fuse_cross_query,
    fuse_per_query,
    reciprocal_rank_fusion,
)

K = 60


def _ids(fused: list[tuple[str, float]]) -> list[str]:
    return [cid for cid, _ in fused]


# ---- reciprocal_rank_fusion --------------------------------------------


def test_rrf_single_list_preserves_order() -> None:
    fused = reciprocal_rank_fusion([[("a", 10.0), ("b", 9.0), ("c", 8.0)]], k=K)
    assert _ids(fused) == ["a", "b", "c"]


def test_rrf_single_list_scores_are_reciprocal_ranks() -> None:
    fused = reciprocal_rank_fusion([[("a", 0.0), ("b", 0.0)]], k=K)
    scores = dict(fused)
    assert scores["a"] == pytest.approx(1.0 / (K + 1))
    assert scores["b"] == pytest.approx(1.0 / (K + 2))


def test_rrf_consensus_beats_top_rank_in_one_list() -> None:
    # 'x' is rank 1 in one list, rank 3 in the other; 'y' is rank 1 in the
    # second list only; 'p' is rank 2 in both (consensus mid-tier).
    # x: 1/61 + 1/63 ; y: 1/61 ; p: 2/62
    fused = reciprocal_rank_fusion(
        [
            [("x", 0.0), ("p", 0.0), ("q", 0.0)],
            [("y", 0.0), ("p", 0.0), ("x", 0.0)],
        ],
        k=K,
    )
    scores = dict(fused)
    assert scores["p"] == pytest.approx(2.0 / 62)
    assert scores["x"] == pytest.approx(1 / 61 + 1 / 63)
    assert scores["y"] == pytest.approx(1 / 61)
    # x (0.032266) and p (0.032258) both beat y (0.016393).
    assert _ids(fused)[:3] == ["x", "p", "y"]


def test_rrf_empty_lists_returns_empty() -> None:
    assert reciprocal_rank_fusion([], k=K) == []
    assert reciprocal_rank_fusion([[], [], []], k=K) == []


def test_rrf_ties_broken_by_chunk_id_ascending() -> None:
    # Two lists each with a single unique chunk at rank 1 -> equal scores.
    fused = reciprocal_rank_fusion([[("b", 0.0)], [("a", 0.0)]], k=K)
    assert _ids(fused) == ["a", "b"]


def test_rrf_rejects_k_below_1() -> None:
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[]], k=0)


def test_rrf_duplicate_in_same_list_counted_once() -> None:
    # A chunk_id appears twice in one list — only its first rank contributes.
    fused = reciprocal_rank_fusion([[("a", 0.0), ("a", 0.0), ("b", 0.0)]], k=K)
    scores = dict(fused)
    assert scores["a"] == pytest.approx(1 / (K + 1))
    assert scores["b"] == pytest.approx(1 / (K + 3))


def test_fuse_per_query_consensus_beats_single_list() -> None:
    fused = fuse_per_query(
        dense=[("both", 0.0), ("only_dense", 0.0)],
        sparse=[("both", 0.0), ("only_sparse", 0.0)],
        k=K,
    )
    assert dict(fused)["both"] == pytest.approx(2 / (K + 1))
    assert _ids(fused)[0] == "both"


def test_fuse_per_query_empty_returns_empty() -> None:
    assert fuse_per_query([], [], k=K) == []


def test_fuse_per_query_k_sensitivity() -> None:
    dense, sparse = [("a", 0.0)], [("b", 0.0)]
    fused_k1 = fuse_per_query(dense, sparse, k=1)
    fused_k1000 = fuse_per_query(dense, sparse, k=1000)
    assert _ids(fused_k1) == ["a", "b"]
    assert dict(fused_k1)["a"] == pytest.approx(1 / 2)
    assert dict(fused_k1000)["a"] == pytest.approx(1 / 1001)


def test_end_to_end_two_query_pipeline() -> None:
    q0 = fuse_per_query(
        dense=[("returns_a", 0.0), ("shared", 0.0)],
        sparse=[("returns_a", 0.0), ("shared", 0.0)],
        k=K,
    )
    q1 = fuse_per_query(
        dense=[("cancel_a", 0.0), ("shared", 0.0)],
        sparse=[("cancel_a", 0.0), ("shared", 0.0)],
        k=K,
    )
    ids = _ids(fuse_cross_query([q0, q1], k=K))
    assert ids[0] == "shared"
    assert ids[1:] == ["cancel_a", "returns_a"]


def test_fuse_cross_query_consensus_boost() -> None:
    fused = fuse_cross_query(
        [
            [("shared", 0.0), ("only_q0", 0.0)],
            [("shared", 0.0), ("only_q1", 0.0)],
        ],
        k=K,
    )
    scores = dict(fused)
    assert scores["shared"] == pytest.approx(2 / (K + 1))
    assert scores["only_q0"] == pytest.approx(1 / (K + 2))
    assert _ids(fused)[0] == "shared"


def test_fuse_cross_query_single_query_preserves_order() -> None:
    fused = fuse_cross_query([[("a", 0.0), ("b", 0.0), ("c", 0.0)]], k=K)
    assert _ids(fused) == ["a", "b", "c"]


def test_fuse_cross_query_empty() -> None:
    assert fuse_cross_query([], k=K) == []
    assert fuse_cross_query([[], []], k=K) == []


# ---- apply_query_quota --------------------------------------------------


def test_quota_truncates_when_over() -> None:
    kept, truncated = apply_query_quota([("a", 0.1), ("b", 0.2), ("c", 0.3), ("d", 0.4)], quota=2)
    assert [c for c, _ in kept] == ["a", "b"]
    assert truncated is True


def test_quota_at_exactly_returns_not_truncated() -> None:
    kept, truncated = apply_query_quota([("a", 0.1), ("b", 0.2)], quota=2)
    assert [c for c, _ in kept] == ["a", "b"]
    assert truncated is False


def test_quota_under_returns_not_truncated() -> None:
    kept, truncated = apply_query_quota([("a", 0.1)], quota=2)
    assert [c for c, _ in kept] == ["a"]
    assert truncated is False


def test_quota_empty_list() -> None:
    kept, truncated = apply_query_quota([], quota=2)
    assert kept == []
    assert truncated is False


def test_quota_rejects_zero_or_negative() -> None:
    with pytest.raises(ValueError):
        apply_query_quota([], quota=0)
    with pytest.raises(ValueError):
        apply_query_quota([], quota=-1)
