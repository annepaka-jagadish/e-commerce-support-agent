"""Eval-wide settings: judge connection, thresholds and filesystem paths."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

EVALS_ROOT = Path(__file__).resolve().parent
DATASETS_DIR = EVALS_ROOT / "datasets"
RETRIEVAL_DATASET = DATASETS_DIR / "retrieval" / "golden_v1.json"
DATA_DIR = EVALS_ROOT / "data"
CHUNKS_DIR = DATA_DIR / "chunks"
RESULTS_DIR = EVALS_ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"
RESULTS_INDEX = RESULTS_DIR / "index.json"

# Fixed before any run; never tuned to make a run pass.
RETRIEVAL_THRESHOLDS = MappingProxyType(
    {
        "contextual_recall": 0.80,
        "contextual_precision": 0.70,
        "contextual_relevancy": 0.50,
    }
)


class JudgeSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="EVAL_JUDGE_",
        env_file=".env",
        extra="ignore",
        frozen=True,
    )

    api_key: SecretStr
    base_url: str
    model: str
    timeout_seconds: float = 60.0
    max_retries: int = 3
    parse_retries: int = 2


@lru_cache
def get_judge_settings() -> JudgeSettings:
    return JudgeSettings()  # type: ignore[call-arg]
