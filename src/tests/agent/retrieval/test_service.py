"""RagRetriever orchestration with fakes only, no network."""

from __future__ import annotations

import asyncio

import pytest

from support_agent.agent.retrieval.config import RetrievalConfig
from tests.agent.retrieval.conftest import (
    FakeDenseEmbedder,
    build_harness,
    make_hit,
)


async def test_single_query_happy_path(config: RetrievalConfig) -> None:
    def on_search(collection, vec_name, vector, limit):
        if vec_name == "dense":
            return [make_hit("c1", 0.9, collection), make_hit("c2", 0.8, collection)]
        return [make_hit("c1", 0.7, collection)]

    h = build_harness(config, on_search=on_search)
    bundle = await h.retriever.search(["return policy"])

    assert bundle.status == "ok"
    assert [c.chunk_id for c in bundle.chunks] == ["c1", "c2"]
    assert [c.rank for c in bundle.chunks] == [1, 2]
    assert bundle.chunks[0].score == pytest.approx(2 / 61)
    assert bundle.chunks[1].score == pytest.approx(1 / 62)
    assert bundle.queries[0].candidate_count == 2
    assert bundle.queries[0].hit_count == 2
    assert bundle.queries[0].truncated is False


async def test_multi_query_consensus_wins(config: RetrievalConfig) -> None:
    embedder = FakeDenseEmbedder(vectors={"return policy": [1.0], "cancel order": [2.0]})

    def on_search(collection, vec_name, vector, limit):
        if vec_name != "dense":
            return []
        if vector == [1.0]:
            return [make_hit("returns_a", 0.9, collection), make_hit("shared", 0.5, collection)]
        if vector == [2.0]:
            return [make_hit("cancel_a", 0.9, collection), make_hit("shared", 0.5, collection)]
        return []

    h = build_harness(config, on_search=on_search, embedder=embedder)
    bundle = await h.retriever.search(["return policy", "cancel order"])

    assert bundle.status == "ok"
    assert bundle.chunks[0].chunk_id == "shared"
    assert set(bundle.chunks[0].matched_query_indices) == {0, 1}
    assert {c.chunk_id for c in bundle.chunks} == {"shared", "returns_a", "cancel_a"}


async def test_three_queries_total_cap(config: RetrievalConfig) -> None:
    embedder = FakeDenseEmbedder(vectors={"q1": [1.0], "q2": [2.0], "q3": [3.0]})

    def on_search(collection, vec_name, vector, limit):
        if vec_name != "dense":
            return []
        q = int(vector[0])
        return [make_hit(f"c{q}_{i}", 0.9 - i * 0.1, collection) for i in range(5)]

    h = build_harness(config, on_search=on_search, embedder=embedder)
    bundle = await h.retriever.search(["q1", "q2", "q3"])

    assert len(bundle.chunks) == 9
    for qr in bundle.queries:
        assert qr.truncated is True
        assert qr.candidate_count == 5
        assert qr.hit_count == 3


async def test_duplicate_queries_deduped(config: RetrievalConfig) -> None:
    h = build_harness(config)
    await h.retriever.search(["Return policy", "return POLICY", "  return policy  "])
    assert h.embedder.calls == [["Return policy"]]


async def test_embed_and_encode_called_once_for_all_queries(
    config: RetrievalConfig,
) -> None:
    h = build_harness(config)
    await h.retriever.search(["a", "b", "c"])
    assert h.embedder.calls == [["a", "b", "c"]]
    assert h.encoder.calls == [["a", "b", "c"]]


async def test_blank_query_raises(config: RetrievalConfig) -> None:
    h = build_harness(config)
    with pytest.raises(ValueError, match="blank"):
        await h.retriever.search(["ok", "   "])


async def test_empty_list_raises(config: RetrievalConfig) -> None:
    h = build_harness(config)
    with pytest.raises(ValueError, match="empty"):
        await h.retriever.search([])


async def test_too_many_queries_raises(config: RetrievalConfig) -> None:
    h = build_harness(config)
    with pytest.raises(ValueError, match="too many"):
        await h.retriever.search(["a", "b", "c", "d"])


async def test_one_query_times_out_partial_status() -> None:
    cfg = RetrievalConfig(query_timeout_seconds=0.05, total_timeout_seconds=0.5)
    embedder = FakeDenseEmbedder(vectors={"fast": [1.0], "slow": [2.0]})

    async def on_search(collection, vec_name, vector, limit):
        if vec_name != "dense":
            return []
        if vector == [2.0]:
            await asyncio.sleep(1.0)
        return [make_hit(f"c_{vector[0]}", 0.9, collection)]

    h = build_harness(cfg, on_search=on_search, embedder=embedder)
    bundle = await h.retriever.search(["fast", "slow"])

    assert bundle.status == "partial"
    assert bundle.queries[0].error is None
    assert bundle.queries[1].error is not None
    assert bundle.queries[1].error.code == "SEARCH_TIMEOUT"
    assert len(bundle.chunks) >= 1


async def test_all_queries_time_out_error_status() -> None:
    cfg = RetrievalConfig(query_timeout_seconds=0.05, total_timeout_seconds=0.5)

    async def on_search(collection, vec_name, vector, limit):
        await asyncio.sleep(1.0)
        return []

    h = build_harness(cfg, on_search=on_search)
    bundle = await h.retriever.search(["a", "b"])

    assert bundle.status == "error"
    assert bundle.chunks == ()
    assert all(q.error is not None for q in bundle.queries)


async def test_search_exception_marks_only_that_query(config: RetrievalConfig) -> None:
    embedder = FakeDenseEmbedder(vectors={"ok": [1.0], "bad": [2.0]})

    def on_search(collection, vec_name, vector, limit):
        if vec_name != "dense":
            return []
        if vector == [2.0]:
            raise RuntimeError("boom")
        return [make_hit("c1", 0.9, collection)]

    h = build_harness(config, on_search=on_search, embedder=embedder)
    bundle = await h.retriever.search(["ok", "bad"])

    assert bundle.status == "partial"
    assert bundle.queries[1].error is not None
    assert bundle.queries[1].error.code == "SEARCH_FAILED"
    assert [c.chunk_id for c in bundle.chunks] == ["c1"]
    assert bundle.chunks[0].score == pytest.approx(1 / 61)


async def test_embed_failure_marks_every_query(config: RetrievalConfig) -> None:
    class BoomEmbedder(FakeDenseEmbedder):
        async def embed(self, texts):
            raise RuntimeError("airouter down")

    h = build_harness(config, embedder=BoomEmbedder())
    bundle = await h.retriever.search(["a", "b"])

    assert bundle.status == "error"
    assert all(q.error and q.error.code == "EMBED_FAILED" for q in bundle.queries)
    assert h.searcher.calls == []


async def test_empty_results_ok_status(config: RetrievalConfig) -> None:
    h = build_harness(config)
    bundle = await h.retriever.search(["nothing matches"])

    assert bundle.status == "ok"
    assert bundle.chunks == ()
    assert bundle.queries[0].candidate_count == 0
    assert bundle.queries[0].error is None


async def test_embedder_receives_stripped_original(config: RetrievalConfig) -> None:
    h = build_harness(config)
    await h.retriever.search(["  hello world  "])
    assert h.embedder.calls == [["hello world"]]


async def test_searcher_called_twice_per_query(config: RetrievalConfig) -> None:
    h = build_harness(config)
    await h.retriever.search(["a", "b"])

    assert len(h.searcher.calls) == 4
    assert {c[0] for c in h.searcher.calls} == {config.collection}
    assert [c[1] for c in h.searcher.calls].count("dense") == 2
    assert [c[1] for c in h.searcher.calls].count("sparse") == 2


async def test_matched_query_indices(config: RetrievalConfig) -> None:
    embedder = FakeDenseEmbedder(vectors={"q0": [1.0], "q1": [2.0]})

    def on_search(collection, vec_name, vector, limit):
        if vec_name != "dense":
            return []
        if vector == [1.0]:
            return [make_hit("shared", 0.9, collection)]
        return [make_hit("shared", 0.9, collection), make_hit("only_q1", 0.5, collection)]

    h = build_harness(config, on_search=on_search, embedder=embedder)
    bundle = await h.retriever.search(["q0", "q1"])

    by_id = {c.chunk_id: c for c in bundle.chunks}
    assert set(by_id["shared"].matched_query_indices) == {0, 1}
    assert set(by_id["only_q1"].matched_query_indices) == {1}


async def test_truncated_false_when_under_quota(config: RetrievalConfig) -> None:
    embedder = FakeDenseEmbedder(vectors={"q0": [1.0], "q1": [2.0]})

    def on_search(collection, vec_name, vector, limit):
        if vec_name != "dense":
            return []
        return [make_hit(f"c_{vector[0]}_0", 0.9, collection)]

    h = build_harness(config, on_search=on_search, embedder=embedder)
    bundle = await h.retriever.search(["q0", "q1"])

    assert all(q.truncated is False for q in bundle.queries)
