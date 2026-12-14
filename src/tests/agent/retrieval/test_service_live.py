"""Live retrieval — marked qdrant_live; skipped when infra is unavailable."""

from __future__ import annotations

import pytest

from support_agent.agent.retrieval.bootstrap import build_retriever
from support_agent.agent.retrieval.service import RagRetriever
from support_agent.core.config import get_settings

pytestmark = pytest.mark.qdrant_live


@pytest.fixture(scope="module")
def retriever() -> RagRetriever:
    try:
        return build_retriever(get_settings())
    except Exception as e:
        pytest.skip(f"retriever unavailable: {e}")


async def test_returns_policy_retrieves_returns_help_page(
    retriever: RagRetriever,
) -> None:
    bundle = await retriever.search(["how many days do I have to return an item"])
    assert bundle.status == "ok"
    assert bundle.chunks, "expected at least one chunk"
    assert any("return" in c.title.lower() or c.topic == "returns" for c in bundle.chunks), [
        (c.title, c.topic) for c in bundle.chunks
    ]


async def test_cancel_query_retrieves_cancel(retriever: RagRetriever) -> None:
    bundle = await retriever.search(["how do I cancel my order"])
    assert bundle.status == "ok"
    assert any("cancel" in c.title.lower() or c.topic == "cancellation" for c in bundle.chunks)


async def test_multi_query_cross_fusion(retriever: RagRetriever) -> None:
    bundle = await retriever.search(["return policy", "cancel order"])
    assert bundle.status == "ok"
    shared = [c for c in bundle.chunks if len(c.matched_query_indices) >= 2]
    topics = {c.topic for c in bundle.chunks}
    assert shared or {"returns", "cancellation"} <= topics


async def test_latency_reasonable(retriever: RagRetriever) -> None:
    bundle = await retriever.search(["return window"])
    assert bundle.latency_ms < 5000
