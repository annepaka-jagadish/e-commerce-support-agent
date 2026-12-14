"""Persist each run and keep the aggregate index."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evals.config import RESULTS_INDEX, RUNS_DIR


def _atomic_write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _index_entry(run: dict[str, Any]) -> dict[str, Any]:
    s = run["summary"]
    return {
        "run_id": run["run_id"],
        "label": run["label"],
        "created_at": run["created_at"],
        "git": run["git"],
        "dataset": run["dataset"],
        "judge_model": run["judge"]["model"],
        "retriever": run["retriever"],
        "thresholds": run["thresholds"],
        "n_questions": s["n_questions"],
        "n_scored": s["n_scored"],
        "metrics": s["metrics"],
        "hit": s["hit"],
        "latency_ms": s["latency_ms"],
    }


def save_run(run: dict[str, Any]) -> Path:
    path = RUNS_DIR / f"{run['run_id']}.json"
    _atomic_write(path, run)
    index: dict[str, Any] = {"runs": []}
    if RESULTS_INDEX.exists():
        index = json.loads(RESULTS_INDEX.read_text(encoding="utf-8"))
    index["runs"].append(_index_entry(run))
    _atomic_write(RESULTS_INDEX, index)
    return path
