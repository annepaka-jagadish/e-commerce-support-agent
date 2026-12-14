"""The three DeepEval retrieval metrics, bound to the shared judge."""

from __future__ import annotations

from collections.abc import Mapping

from deepeval.metrics import (
    BaseMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
)
from deepeval.models import DeepEvalBaseLLM

METRIC_KEYS = ("contextual_recall", "contextual_precision", "contextual_relevancy")


def build_metrics(judge: DeepEvalBaseLLM, thresholds: Mapping[str, float]) -> list[BaseMetric]:
    return [
        ContextualRecallMetric(
            threshold=thresholds["contextual_recall"],
            model=judge,
            include_reason=True,
            async_mode=True,
        ),
        ContextualPrecisionMetric(
            threshold=thresholds["contextual_precision"],
            model=judge,
            include_reason=True,
            async_mode=True,
        ),
        # ContextualRelevancyMetric(
        #     threshold=thresholds["contextual_relevancy"],
        #     model=judge,
        #     include_reason=True,
        #     async_mode=True,
        # ),
    ]


def metric_key(name: str) -> str | None:
    lowered = name.lower()
    for key in METRIC_KEYS:
        if key.replace("_", " ") in lowered:
            return key
    return None
