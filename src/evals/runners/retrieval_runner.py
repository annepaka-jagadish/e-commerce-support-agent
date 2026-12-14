"""Single-query retrieval evaluation: retrieve, judge with DeepEval, summarise."""

from __future__ import annotations

import asyncio
import contextlib
import re
import subprocess
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from deepeval import evaluate
from deepeval.evaluate import AsyncConfig, CacheConfig, DisplayConfig, ErrorConfig
from deepeval.test_case import LLMTestCase

from evals.config import RETRIEVAL_THRESHOLDS
from evals.datasets.schema import Question
from evals.judge import AirouterJudge
from evals.metrics.retrieval import METRIC_KEYS, build_metrics, metric_key
from support_agent.agent.retrieval.bootstrap import build_retriever
from support_agent.agent.retrieval.types import Retriever
from support_agent.core.config import get_settings

_PLACEHOLDER_OUTPUT = "(retrieval-only evaluation: no generated answer)"
_KS = (1, 3, 5)


@dataclass
class Retrieved:
    status: str
    latency_ms: int
    error: str | None = None
    chunks: list[dict[str, Any]] = field(default_factory=list)
    context: list[str] = field(default_factory=list)


def _context_string(c: Any) -> str:
    path = [h for h in c.heading_path if h != "(continued)"] or [c.title]
    return f"{' > '.join(path)}\n{c.raw_text.strip()}"


async def collect(
    questions: list[Question], retriever: Retriever, depth: int, rrf_k: int
) -> dict[str, Retrieved]:
    with contextlib.suppress(Exception):
        await retriever.search(["warm up"], candidate_depth=depth, rrf_k=rrf_k)

    out: dict[str, Retrieved] = {}
    for q in questions:
        try:
            bundle = await retriever.search([q.question], candidate_depth=depth, rrf_k=rrf_k)
        except Exception as e:  # noqa: BLE001
            out[q.id] = Retrieved("error", 0, f"{type(e).__name__}: {e}")
            continue
        err = None
        if bundle.status != "ok":
            qr_err = bundle.queries[0].error
            err = qr_err.code if qr_err else bundle.status.upper()
        elif not bundle.chunks:
            err = "NO_RESULTS"
        out[q.id] = Retrieved(
            status=bundle.status,
            latency_ms=bundle.latency_ms,
            error=err,
            chunks=[
                {
                    "rank": c.rank,
                    "score": round(c.score, 5),
                    "chunk_id": c.chunk_id,
                    "doc_id": c.doc_id,
                    "title": c.title,
                    "heading_path": list(c.heading_path),
                    "snippet": c.raw_text[:200],
                }
                for c in bundle.chunks
            ],
            context=[_context_string(c) for c in bundle.chunks] if err is None else [],
        )
    return out


def _first_rank(chunks: list[dict[str, Any]], key: str, wanted: frozenset[str]) -> int | None:
    for c in chunks:
        if c[key] in wanted:
            return int(c["rank"])
    return None


def _extract_scores(result: Any, questions: list[Question]) -> dict[str, dict[str, Any]]:
    known = {q.id for q in questions}
    by_input = {q.question: q.id for q in questions}
    scores: dict[str, dict[str, Any]] = defaultdict(dict)
    for tr in result.test_results:
        qid = tr.name if getattr(tr, "name", None) in known else by_input.get(tr.input)
        if qid is None:
            continue
        for md in tr.metrics_data or []:
            key = metric_key(md.name)
            if key is None:
                continue
            scores[qid][key] = {
                "score": md.score,
                "passed": md.success,
                "reason": md.reason,
                "error": md.error,
            }
    return dict(scores)


def _mean(vals: list[float]) -> float | None:
    return round(sum(vals) / len(vals), 4) if vals else None


def _pct(vals: list[int], p: float) -> int | None:
    if not vals:
        return None
    s = sorted(vals)
    return s[min(len(s) - 1, round(p * (len(s) - 1)))]


def _summarize(records: list[dict[str, Any]], thresholds: dict[str, float]) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    for key in METRIC_KEYS:
        scored = [
            r["metrics"][key]
            for r in records
            if key in r["metrics"]
            and r["metrics"][key]["score"] is not None
            and not r["metrics"][key]["error"]
        ]
        mean = _mean([m["score"] for m in scored])
        metrics[key] = {
            "mean": mean,
            "threshold": thresholds[key],
            "mean_passes": mean is not None and mean >= thresholds[key],
            "pass_rate": _mean([1.0 if m["passed"] else 0.0 for m in scored]),
            "scored": len(scored),
            "errors": sum(1 for r in records if key in r["metrics"] and r["metrics"][key]["error"]),
        }

    n = len(records)
    hit: dict[str, Any] = {}
    for label, field_name in (("doc", "doc_rank"), ("chunk", "chunk_rank")):
        ranks = [r["retrieval"][field_name] for r in records]
        for k in _KS:
            hit[f"{label}_hit@{k}"] = round(sum(1 for x in ranks if x and x <= k) / n, 4)
        hit[f"{label}_mrr"] = round(sum(1 / x for x in ranks if x) / n, 4)

    by_cat: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        for key, m in r["metrics"].items():
            if m["score"] is not None and not m["error"]:
                by_cat[r["category"]][key].append(m["score"])
    categories = {cat: {k: _mean(v) for k, v in per.items()} for cat, per in sorted(by_cat.items())}

    latencies = [r["retrieval"]["latency_ms"] for r in records if r["retrieval"]["error"] is None]
    return {
        "n_questions": n,
        "n_scored": sum(1 for r in records if r["metrics"]),
        "retrieval_failures": sum(1 for r in records if r["retrieval"]["error"]),
        "metrics": metrics,
        "hit": hit,
        "by_category": categories,
        "latency_ms": {"p50": _pct(latencies, 0.5), "p95": _pct(latencies, 0.95)},
    }


def _git_state() -> str:
    def run(*args: str) -> str:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, timeout=5, check=False
        ).stdout.strip()

    try:
        sha = run("rev-parse", "--short", "HEAD")
        dirty = bool(run("status", "--porcelain"))
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return f"{sha}{'-dirty' if dirty else ''}" if sha else "unknown"


def run_eval(
    questions: list[Question],
    *,
    dataset_info: dict[str, Any],
    judge: AirouterJudge,
    label: str,
    candidate_depth: int,
    rrf_k: int,
    concurrency: int,
    extra_collections: tuple[str, ...] = (),
) -> dict[str, Any]:
    thresholds = dict(RETRIEVAL_THRESHOLDS)
    settings = get_settings()
    retriever = build_retriever(settings, extra_collections=extra_collections)
    retrieved = asyncio.run(collect(questions, retriever, candidate_depth, rrf_k))

    cases = [
        LLMTestCase(
            name=q.id,
            input=q.question,
            actual_output=_PLACEHOLDER_OUTPUT,
            expected_output=q.expected_output,
            retrieval_context=retrieved[q.id].context,
        )
        for q in questions
        if retrieved[q.id].context
    ]
    scores: dict[str, dict[str, Any]] = {}
    if cases:
        result = evaluate(
            test_cases=cases,
            metrics=build_metrics(judge, thresholds),
            identifier=label,
            async_config=AsyncConfig(run_async=True, max_concurrent=concurrency),
            display_config=DisplayConfig(print_results=True, show_indicator=True),
            cache_config=CacheConfig(use_cache=False, write_cache=False),
            error_config=ErrorConfig(ignore_errors=True),
        )
        scores = _extract_scores(result, questions)

    records = []
    for q in questions:
        r = retrieved[q.id]
        records.append(
            {
                "id": q.id,
                "category": q.category,
                "difficulty": q.difficulty,
                "question": q.question,
                "retrieval": {
                    "status": r.status,
                    "error": r.error,
                    "latency_ms": r.latency_ms,
                    "doc_rank": _first_rank(r.chunks, "doc_id", q.doc_ids),
                    "chunk_rank": _first_rank(r.chunks, "chunk_id", q.chunk_ids),
                    "chunks": r.chunks,
                },
                "metrics": scores.get(q.id, {}),
            }
        )

    now = datetime.now(UTC)
    safe_label = re.sub(r"[^A-Za-z0-9_.-]", "-", label)
    return {
        "run_id": f"{now:%Y%m%d-%H%M%S}_{safe_label}",
        "label": label,
        "created_at": now.isoformat(),
        "git": _git_state(),
        "dataset": dataset_info,
        "judge": {"model": judge.get_model_name(), "usage": judge.usage.snapshot()},
        "retriever": {
            "candidate_depth": candidate_depth,
            "rrf_k": rrf_k,
            "embed_model": settings.embed_model_id,
            "extra_collections": list(extra_collections),
        },
        "thresholds": thresholds,
        "summary": _summarize(records, thresholds),
        "questions": records,
    }


def print_summary(run: dict[str, Any]) -> None:
    s = run["summary"]
    print(f"\n{'=' * 64}\nrun {run['run_id']}  git={run['git']}  judge={run['judge']['model']}")
    print(
        f"questions={s['n_questions']}  scored={s['n_scored']}  "
        f"retrieval_failures={s['retrieval_failures']}"
    )
    print(f"\n{'metric':<22}{'mean':>8}{'threshold':>11}{'pass_rate':>11}{'errors':>8}   result")
    for key, m in s["metrics"].items():
        mean = "n/a" if m["mean"] is None else f"{m['mean']:.3f}"
        rate = "n/a" if m["pass_rate"] is None else f"{m['pass_rate']:.0%}"
        verdict = "PASS" if m["mean_passes"] else "FAIL"
        print(f"{key:<22}{mean:>8}{m['threshold']:>11.2f}{rate:>11}{m['errors']:>8}   {verdict}")
    h = s["hit"]
    print("\nmanual check against dataset sources (denominator = all questions)")
    print(f"{'':<8}{'hit@1':>8}{'hit@3':>8}{'hit@5':>8}{'MRR':>8}")
    for label in ("doc", "chunk"):
        print(
            f"{label:<8}{h[f'{label}_hit@1']:>8.2f}{h[f'{label}_hit@3']:>8.2f}"
            f"{h[f'{label}_hit@5']:>8.2f}{h[f'{label}_mrr']:>8.2f}"
        )
    lat = s["latency_ms"]
    print(f"\nretrieval latency p50={lat['p50']}ms  p95={lat['p95']}ms")
    print(f"judge usage: {run['judge']['usage']}")
