"""RagRetriever: batched embed, parallel dense+sparse search, RRF fusion."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Literal

from support_agent.agent.retrieval.config import RetrievalConfig
from support_agent.agent.retrieval.errors import RetrievalErrorCode
from support_agent.agent.retrieval.fusion import (
    apply_query_quota,
    fuse_cross_query,
    fuse_per_query,
)
from support_agent.agent.retrieval.types import (
    DenseEmbedder,
    QueryResult,
    RetrievalError,
    RetrievedBundle,
    RetrievedChunk,
    SearchHit,
    SparseEncoder,
    SparseVector,
    VectorSearcher,
)

log = logging.getLogger(__name__)

type _Prepared = list[tuple[int, str, str]]


@dataclass
class _QueryExec:
    query_idx: int
    text: str
    canonical: str
    fused: list[tuple[str, float]] = field(default_factory=list)
    chunk_data: dict[str, SearchHit] = field(default_factory=dict)
    candidate_count: int = 0
    truncated: bool = False
    error: RetrievalError | None = None


def _prepare(queries: list[str], config: RetrievalConfig) -> _Prepared:
    if not queries:
        raise ValueError("queries must not be empty")
    if len(queries) > config.max_queries:
        raise ValueError(f"too many queries: {len(queries)} > {config.max_queries}")
    prepared: _Prepared = []
    seen: set[str] = set()
    for idx, q in enumerate(queries):
        if not q.strip():
            raise ValueError(f"query {idx} is blank")
        if len(q) > config.query_char_limit:
            raise ValueError(f"query {idx} exceeds {config.query_char_limit} chars")
        canon = q.strip().lower()
        if canon in seen:
            continue
        seen.add(canon)
        prepared.append((idx, q.strip(), canon))
    return prepared


def _error_bundle(
    prepared: _Prepared, code: RetrievalErrorCode, message: str, start: float
) -> RetrievedBundle:
    return RetrievedBundle(
        status="error",
        chunks=(),
        queries=tuple(
            QueryResult(
                text=text,
                canonical=canon,
                candidate_count=0,
                hit_count=0,
                truncated=False,
                error=RetrievalError(query_index=idx, code=code.value, message=message),
            )
            for idx, text, canon in prepared
        ),
        total_candidates_searched=0,
        latency_ms=int((time.monotonic() - start) * 1000),
    )


class RagRetriever:
    def __init__(
        self,
        *,
        embedder: DenseEmbedder,
        encoder: SparseEncoder,
        searcher: VectorSearcher,
        config: RetrievalConfig,
    ) -> None:
        self._embedder = embedder
        self._encoder = encoder
        self._searcher = searcher
        self._config = config

    async def search(
        self,
        queries: list[str],
        *,
        candidate_depth: int = 10,
        rrf_k: int = 60,
    ) -> RetrievedBundle:
        start = time.monotonic()
        prepared = _prepare(queries, self._config)
        n = len(prepared)
        quota = self._config.per_query_k[n]
        texts = [text for _, text, _ in prepared]

        try:
            async with asyncio.timeout(self._config.total_timeout_seconds):
                try:
                    async with asyncio.timeout(self._config.query_timeout_seconds):
                        dense = await self._embedder.embed(texts)
                        sparse = await self._encoder.encode(texts)
                except Exception:
                    log.exception("query embedding failed")
                    return _error_bundle(
                        prepared,
                        RetrievalErrorCode.EMBED_FAILED,
                        "embedding failed",
                        start,
                    )
                results = await asyncio.gather(
                    *[
                        self._exec_query(
                            idx, text, canon, dense[i], sparse[i], candidate_depth, rrf_k
                        )
                        for i, (idx, text, canon) in enumerate(prepared)
                    ]
                )
        except TimeoutError:
            log.error("retrieval exceeded total timeout")
            return _error_bundle(
                prepared,
                RetrievalErrorCode.SEARCH_TIMEOUT,
                "retrieval timed out",
                start,
            )

        ok = [r for r in results if r.error is None]
        if not ok:
            status: Literal["ok", "partial", "error"] = "error"
        elif len(ok) == n:
            status = "ok"
        else:
            status = "partial"

        for r in ok:
            r.fused, r.truncated = apply_query_quota(r.fused, quota=quota)

        if len(ok) == 1:
            final = ok[0].fused
        else:
            final = fuse_cross_query([r.fused for r in ok], k=rrf_k)[: n * quota]
        final_ids = {cid for cid, _ in final}

        matched: dict[str, set[int]] = {}
        for r in ok:
            for cid, _ in r.fused:
                matched.setdefault(cid, set()).add(r.query_idx)

        return RetrievedBundle(
            status=status,
            chunks=tuple(
                _build_chunk(cid, score, rank, matched, ok)
                for rank, (cid, score) in enumerate(final, start=1)
            ),
            queries=tuple(_build_query_result(r, final_ids) for r in results),
            total_candidates_searched=sum(r.candidate_count for r in results),
            latency_ms=int((time.monotonic() - start) * 1000),
        )

    async def _exec_query(
        self,
        idx: int,
        text: str,
        canon: str,
        dense_vec: list[float],
        sparse_vec: SparseVector,
        depth: int,
        k: int,
    ) -> _QueryExec:
        collections = (self._config.collection, *self._config.extra_collections)
        try:
            async with asyncio.timeout(self._config.query_timeout_seconds):
                tasks = []
                for col in collections:
                    tasks.append(self._searcher.search(col, "dense", dense_vec, limit=depth))
                    tasks.append(self._searcher.search(col, "sparse", sparse_vec, limit=depth))
                all_hits = await asyncio.gather(*tasks)
        except TimeoutError:
            log.error("query %d timed out", idx)
            return _QueryExec(
                idx,
                text,
                canon,
                error=RetrievalError(
                    query_index=idx,
                    code=RetrievalErrorCode.SEARCH_TIMEOUT.value,
                    message="retrieval timed out",
                ),
            )
        except Exception:
            log.exception("query %d search failed", idx)
            return _QueryExec(
                idx,
                text,
                canon,
                error=RetrievalError(
                    query_index=idx,
                    code=RetrievalErrorCode.SEARCH_FAILED.value,
                    message="retrieval failed",
                ),
            )

        dense_lists = all_hits[0::2]
        sparse_lists = all_hits[1::2]
        ranked: list[list[tuple[str, float]]] = []
        for d, s in zip(dense_lists, sparse_lists, strict=True):
            ranked.append([(h.chunk_id, h.score) for h in d])
            ranked.append([(h.chunk_id, h.score) for h in s])

        chunk_data = {h.chunk_id: h for hits in all_hits for h in hits}
        fused = fuse_per_query(*ranked, k=k)
        return _QueryExec(
            query_idx=idx,
            text=text,
            canonical=canon,
            fused=fused,
            chunk_data=chunk_data,
            candidate_count=len(fused),
        )


def _build_query_result(r: _QueryExec, final_ids: set[str]) -> QueryResult:
    if r.error is not None:
        return QueryResult(
            text=r.text,
            canonical=r.canonical,
            candidate_count=0,
            hit_count=0,
            truncated=False,
            error=r.error,
        )
    return QueryResult(
        text=r.text,
        canonical=r.canonical,
        candidate_count=r.candidate_count,
        hit_count=sum(1 for cid, _ in r.fused if cid in final_ids),
        truncated=r.truncated,
    )


def _build_chunk(
    chunk_id: str,
    score: float,
    rank: int,
    matched: dict[str, set[int]],
    ok: list[_QueryExec],
) -> RetrievedChunk:
    hit = next(r.chunk_data[chunk_id] for r in ok if chunk_id in r.chunk_data)
    p: dict[str, Any] = hit.payload
    return RetrievedChunk(
        chunk_id=chunk_id,
        doc_id=p["doc_id"],
        source=p["source"],
        source_collection=hit.source_collection,
        text=p["text"],
        raw_text=p["raw_text"],
        title=p["title"],
        heading_path=tuple(p["heading_path"]),
        section_number=p.get("section_number"),
        provision_label=p.get("provision_label"),
        source_url=p.get("source_url", ""),
        authority_level=p["authority_level"],
        doc_type=p["doc_type"],
        topic=p.get("topic"),
        language=p["language"],
        score=score,
        rank=rank,
        matched_query_indices=tuple(sorted(matched[chunk_id])),
    )
