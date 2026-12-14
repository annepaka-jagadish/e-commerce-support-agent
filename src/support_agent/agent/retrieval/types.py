from __future__ import annotations

from typing import Annotated, Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

_NonNegInt = Annotated[int, Field(ge=0)]
_PosInt = Annotated[int, Field(ge=1)]


class _Base(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class RetrievalError(_Base):
    query_index: _NonNegInt
    code: str
    message: str


class QueryResult(_Base):
    text: str
    canonical: str
    candidate_count: _NonNegInt
    hit_count: _NonNegInt
    truncated: bool
    error: RetrievalError | None = None


class RetrievedChunk(_Base):
    chunk_id: str
    doc_id: str
    source: str
    source_collection: str

    text: str
    raw_text: str

    title: str
    heading_path: tuple[str, ...]
    section_number: str | None = None
    provision_label: str | None = None
    source_url: str

    authority_level: str
    doc_type: str
    topic: str | None = None
    language: str

    score: float
    rank: _PosInt

    matched_query_indices: tuple[int, ...] = ()


class RetrievedBundle(_Base):
    status: Literal["ok", "partial", "error"]
    chunks: tuple[RetrievedChunk, ...] = ()
    queries: tuple[QueryResult, ...] = ()
    total_candidates_searched: _NonNegInt
    latency_ms: _NonNegInt


class Retriever(Protocol):
    async def search(
        self,
        queries: list[str],
        *,
        candidate_depth: int = 10,
        rrf_k: int = 60,
    ) -> RetrievedBundle: ...


class SparseVector(_Base):
    indices: tuple[int, ...]
    values: tuple[float, ...]


class SearchHit(_Base):
    chunk_id: str
    score: float
    source_collection: str
    payload: dict[str, Any]


class DenseEmbedder(Protocol):
    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class SparseEncoder(Protocol):
    async def encode(self, texts: list[str]) -> list[SparseVector]: ...


class VectorSearcher(Protocol):
    async def search(
        self,
        collection: str,
        vector_name: str,
        vector: list[float] | SparseVector,
        *,
        limit: int,
    ) -> list[SearchHit]: ...
