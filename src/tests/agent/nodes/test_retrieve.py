"""Unit tests for the retrieve node. Fake retriever, no Qdrant, no graph."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any
from unittest.mock import MagicMock

import pytest

from support_agent.agent.contracts.actions import RetrieveAction
from support_agent.agent.contracts.halt import HaltReason
from support_agent.agent.contracts.messages import ToolStep
from support_agent.agent.contracts.state import TurnEnv, TurnState, initial_state
from support_agent.agent.guards.limits import TurnLimits
from support_agent.agent.nodes.retrieve import make_retrieve_node, retrieve_key
from support_agent.agent.retrieval.types import (
    QueryResult,
    RetrievedBundle,
    RetrievedChunk,
)
from support_agent.agent.tools.context import ToolContext


def _limits(**overrides) -> TurnLimits:
    base = dict(
        max_steps=8,
        max_tool_calls=6,
        max_repeated_calls=2,
        max_tool_failures=3,
        max_invalid_actions=3,
        token_budget=8000,
        turn_timeout_seconds=30.0,
    )
    base.update(overrides)
    return TurnLimits(**base)


def _env() -> TurnEnv:
    return TurnEnv(
        user_message="hi",
        history=(),
        tool_ctx=MagicMock(spec=ToolContext),
        today=datetime.now(UTC).date(),
        started_at=0.0,
        deadline=1000.0,
    )


def _chunk(chunk_id: str = "c1", rank: int = 1) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        doc_id="doc1",
        source="amazon_in",
        source_collection="rag_voyage-4_structural",
        text="t",
        raw_text="raw",
        title="T",
        heading_path=("H",),
        source_url="",
        authority_level="primary",
        doc_type="help_page",
        language="en",
        score=0.03,
        rank=rank,
        matched_query_indices=(0,),
    )


def _bundle(
    status: str = "ok", chunks: tuple[RetrievedChunk, ...] = (_chunk(),)
) -> RetrievedBundle:
    return RetrievedBundle(
        status=status,  # type: ignore[arg-type]
        chunks=chunks,
        queries=(
            QueryResult(
                text="q",
                canonical="q",
                candidate_count=len(chunks),
                hit_count=len(chunks),
                truncated=False,
            ),
        ),
        total_candidates_searched=len(chunks),
        latency_ms=10,
    )


class FakeRetriever:
    def __init__(self, bundle: RetrievedBundle) -> None:
        self.bundle = bundle
        self.calls: list[list[str]] = []

    async def search(self, queries: list[str], **_: Any) -> RetrievedBundle:
        self.calls.append(list(queries))
        return self.bundle


def _state(**overrides: Any) -> TurnState:
    s = initial_state()
    s.update(overrides)
    return s


def _pending(
    call_id: str = "call1", queries: tuple[str, ...] = ("return policy",)
) -> RetrieveAction:
    return RetrieveAction(call_id=call_id, queries=queries)


def test_happy_path() -> None:
    r = FakeRetriever(_bundle())
    node = make_retrieve_node(retriever=r, limits=_limits())
    out = asyncio.run(node(_state(pending_retrieve=_pending()), _env()))

    assert out["pending_retrieve"] is None
    assert out["tool_calls"] == 1
    assert out["retrieve_calls"] == 1
    assert out["tool_failures"] == 0
    assert len(out["items"]) == 1
    step = out["items"][0]
    assert isinstance(step, ToolStep)
    assert step.tool == "retrieve"
    assert step.call_id == "call1"
    assert step.arguments == {"queries": ["return policy"]}
    assert step.observation["status"] == "ok"
    assert r.calls == [["return policy"]]


def test_multi_query_passed_in_order() -> None:
    r = FakeRetriever(_bundle())
    node = make_retrieve_node(retriever=r, limits=_limits())
    queries = ("returns", "cancellation", "shipping")
    asyncio.run(node(_state(pending_retrieve=_pending(queries=queries)), _env()))
    assert r.calls == [list(queries)]


def test_partial_status_is_not_failure() -> None:
    r = FakeRetriever(_bundle(status="partial"))
    node = make_retrieve_node(retriever=r, limits=_limits())
    out = asyncio.run(node(_state(pending_retrieve=_pending()), _env()))
    assert out["tool_failures"] == 0


def test_error_status_counts_as_failure() -> None:
    r = FakeRetriever(_bundle(status="error", chunks=()))
    node = make_retrieve_node(retriever=r, limits=_limits())
    out = asyncio.run(node(_state(pending_retrieve=_pending()), _env()))
    assert out["tool_failures"] == 1


def test_no_results_is_not_failure() -> None:
    r = FakeRetriever(_bundle(status="ok", chunks=()))
    node = make_retrieve_node(retriever=r, limits=_limits())
    out = asyncio.run(node(_state(pending_retrieve=_pending()), _env()))
    assert out["tool_failures"] == 0


def test_call_counts_keyed_by_sorted_canonical_queries() -> None:
    r = FakeRetriever(_bundle())
    node = make_retrieve_node(retriever=r, limits=_limits())
    action = _pending(queries=("B", "a", "  A  "))
    out = asyncio.run(node(_state(pending_retrieve=action), _env()))
    # "A" and "  A  " canonicalize to the same; sorted set is ["a", "b"]
    assert out["call_counts"] == {"retrieve:a|b": 1}


def test_retrieve_key_order_independent() -> None:
    assert retrieve_key(_pending(queries=("a", "b"))) == retrieve_key(_pending(queries=("b", "a")))
    assert retrieve_key(_pending(queries=("A", "b"))) == retrieve_key(_pending(queries=("b", "a")))


def test_over_budget_halts_without_calling_retriever() -> None:
    r = FakeRetriever(_bundle())
    node = make_retrieve_node(retriever=r, limits=_limits(max_tool_calls=0))
    out = asyncio.run(node(_state(pending_retrieve=_pending()), _env()))
    assert out["halt_reason"] == HaltReason.MAX_TOOL_CALLS
    assert out["pending_retrieve"] is None
    assert "items" not in out
    assert r.calls == []


def test_missing_pending_raises() -> None:
    r = FakeRetriever(_bundle())
    node = make_retrieve_node(retriever=r, limits=_limits())
    with pytest.raises(RuntimeError, match="without a pending"):
        asyncio.run(node(_state(), _env()))


def test_prior_items_preserved() -> None:
    from support_agent.agent.contracts.messages import Notice

    r = FakeRetriever(_bundle())
    node = make_retrieve_node(retriever=r, limits=_limits())
    prior = Notice(text="a prior notice")
    out = asyncio.run(node(_state(pending_retrieve=_pending(), items=[prior]), _env()))
    assert out["items"][0] is prior
    assert len(out["items"]) == 2
