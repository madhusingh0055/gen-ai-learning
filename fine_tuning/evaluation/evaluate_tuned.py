"""Evaluate fine-tuned model checkpoint when available (never fabricates metrics)."""

from __future__ import annotations

from fine_tuning.evaluation.metrics import compute_metrics
from fine_tuning.schemas import ClassificationLabel, SupportExample


def evaluate_predictions(examples: list[SupportExample], preds: list[ClassificationLabel | None], *, model_id: str) -> dict:
    m = compute_metrics(examples, preds)
    m["model_id"] = model_id
    return m
