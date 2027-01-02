"""Document extraction and duplicate-detection precision/recall evaluators."""

from __future__ import annotations


def precision_recall(predicted: set[str], expected: set[str]) -> dict[str, float]:
    tp = len(predicted & expected)
    prec = tp / len(predicted) if predicted else (1.0 if not expected else 0.0)
    rec = tp / len(expected) if expected else 1.0
    return {"precision": round(prec, 4), "recall": round(rec, 4)}
