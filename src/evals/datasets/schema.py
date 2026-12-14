"""Golden dataset schema, loader and lint checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Category = Literal[
    "returns",
    "payments",
    "refunds",
    "general",
    "shipping",
    "addresses",
    "orders",
    "cancellation",
    "account",
]
Difficulty = Literal["easy", "medium", "hard"]
MAX_EXPECTED_WORDS = 90


class _Base(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Source(_Base):
    doc_id: str
    doc_title: str = ""
    heading_path: tuple[str, ...] = ()
    chunk_ids: tuple[str, ...] = Field(min_length=1)


class Question(_Base):
    id: str = Field(pattern=r"^q\d{3}$")
    question: str = Field(min_length=5)
    expected_output: str = Field(min_length=20)
    category: Category
    difficulty: Difficulty
    sources: tuple[Source, ...] = Field(min_length=1)
    notes: str = ""

    @property
    def doc_ids(self) -> frozenset[str]:
        return frozenset(s.doc_id for s in self.sources)

    @property
    def chunk_ids(self) -> frozenset[str]:
        return frozenset(c for s in self.sources for c in s.chunk_ids)


class GoldenDataset(_Base):
    version: str
    description: str
    created_at: str
    questions: tuple[Question, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique(self) -> GoldenDataset:
        ids = [q.id for q in self.questions]
        texts = [q.question.strip().lower() for q in self.questions]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate question ids")
        if len(set(texts)) != len(texts):
            raise ValueError("duplicate question text")
        return self


def load_dataset(path: Path) -> GoldenDataset:
    return GoldenDataset.model_validate_json(path.read_text(encoding="utf-8"))


def lint_dataset(ds: GoldenDataset, chunks_path: Path) -> tuple[list[str], list[str]]:
    """Return (errors, warnings). Errors block a run."""
    errors: list[str] = []
    warnings: list[str] = []
    known: dict[str, str] | None = None
    if chunks_path.exists():
        data = json.loads(chunks_path.read_text(encoding="utf-8"))
        known = {c["chunk_id"]: c["doc_id"] for c in data["chunks"]}
    else:
        warnings.append(f"{chunks_path} not found: source chunk ids not verified")

    for q in ds.questions:
        words = len(q.expected_output.split())
        if words > MAX_EXPECTED_WORDS:
            warnings.append(
                f"{q.id}: expected_output is {words} words (> {MAX_EXPECTED_WORDS}); "
                "long answers depress recall and inflate precision"
            )
        if known is None:
            continue
        for s in q.sources:
            for cid in s.chunk_ids:
                if cid not in known:
                    errors.append(f"{q.id}: chunk_id {cid} not in sampled chunks")
                elif known[cid] != s.doc_id:
                    errors.append(
                        f"{q.id}: chunk {cid} belongs to doc {known[cid]}, not {s.doc_id}"
                    )
    return errors, warnings
