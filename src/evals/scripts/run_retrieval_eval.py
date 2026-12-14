"""Run the single-query retrieval evaluation: python -m evals.scripts.run_retrieval_eval"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

from evals.config import CHUNKS_DIR, RETRIEVAL_DATASET
from evals.datasets.schema import lint_dataset, load_dataset
from evals.judge import AirouterJudge
from evals.runners.ledger import save_run
from evals.runners.retrieval_runner import print_summary, run_eval


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="baseline")
    ap.add_argument("--dataset", type=Path, default=RETRIEVAL_DATASET)
    ap.add_argument("--ids", help="comma-separated question ids, e.g. q001,q002")
    ap.add_argument("--limit", type=int, help="only the first N questions")
    ap.add_argument("--concurrency", type=int, default=5)
    ap.add_argument("--candidate-depth", type=int, default=10)
    ap.add_argument("--rrf-k", type=int, default=60)
    ap.add_argument(
        "--extra-collection",
        action="append",
        default=[],
        help="extra Qdrant collection(s) to search (repeatable)",
    )
    ap.add_argument("--skip-source-check", action="store_true")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    ds = load_dataset(args.dataset)
    errors, warnings = lint_dataset(ds, CHUNKS_DIR / "chunks.json")
    for w in warnings:
        print(f"warning: {w}")
    if errors and not args.skip_source_check:
        for e in errors:
            print(f"error: {e}")
        print("fix the dataset or pass --skip-source-check")
        return 2

    questions = list(ds.questions)
    if args.ids:
        wanted = {i.strip() for i in args.ids.split(",")}
        questions = [q for q in questions if q.id in wanted]
    if args.limit:
        questions = questions[: args.limit]
    if not questions:
        print("no questions selected")
        return 2

    judge = AirouterJudge()
    t0 = time.perf_counter()
    judge.generate("Reply with the word: ok")
    print(f"judge warm-up: {int((time.perf_counter() - t0) * 1000)}ms")

    run = run_eval(
        questions,
        dataset_info={
            "version": ds.version,
            "path": args.dataset.name,
            "sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest()[:16],
            "n_total": len(ds.questions),
            "n_run": len(questions),
        },
        judge=judge,
        label=args.label,
        candidate_depth=args.candidate_depth,
        rrf_k=args.rrf_k,
        concurrency=args.concurrency,
        extra_collections=tuple(args.extra_collection),
    )
    print_summary(run)
    if not args.no_save:
        print(f"saved: {save_run(run)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
