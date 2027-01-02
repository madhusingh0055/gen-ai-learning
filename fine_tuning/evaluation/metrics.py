"""Classification evaluation metrics (accuracy, Macro F1, precision/recall, confusion matrix)."""

from __future__ import annotations

from typing import Any

from fine_tuning.config import ALLOWED_CATEGORIES
from fine_tuning.schemas import ClassificationLabel, SupportExample


def compute_metrics(
    examples: list[SupportExample],
    predictions: list[ClassificationLabel | None],
) -> dict[str, Any]:
    n = len(examples)
    if n == 0:
        return {"count": 0}

    valid_json = sum(1 for p in predictions if p is not None)
    cat_correct = sum(1 for e, p in zip(examples, predictions) if p is not None and p.category == e.category)
    prio_correct = sum(1 for e, p in zip(examples, predictions) if p is not None and p.priority == e.priority)
    human_correct = sum(1 for e, p in zip(examples, predictions) if p is not None and p.requires_human == e.requires_human)

    per_class: dict[str, dict[str, float]] = {}
    f1s: list[float] = []
    matrix: dict[str, dict[str, int]] = {c: {c2: 0 for c2 in ALLOWED_CATEGORIES} for c in ALLOWED_CATEGORIES}

    for e, p in zip(examples, predictions):
        if p is not None and p.category in matrix:
            matrix[e.category][p.category] += 1

    for cat in ALLOWED_CATEGORIES:
        tp = sum(1 for e, p in zip(examples, predictions) if p is not None and e.category == cat and p.category == cat)
        fp = sum(1 for e, p in zip(examples, predictions) if p is not None and e.category != cat and p.category == cat)
        fn = sum(1 for e, p in zip(examples, predictions) if e.category == cat and (p is None or p.category != cat))
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        per_class[cat] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}
        f1s.append(f1)

    return {
        "count": n,
        "json_validity": round(valid_json / n, 4),
        "category_accuracy": round(cat_correct / n, 4),
        "macro_f1": round(sum(f1s) / len(f1s), 4),
        "priority_accuracy": round(prio_correct / n, 4),
        "requires_human_accuracy": round(human_correct / n, 4),
        "per_class": per_class,
        "confusion_matrix": matrix,
    }
