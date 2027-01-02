"""Compare baseline vs tuned metrics transparently (never hides regressions)."""

from __future__ import annotations


def compare_models(baseline_metrics: dict, tuned_metrics: dict) -> dict:
    delta_acc = round(tuned_metrics.get("category_accuracy", 0.0) - baseline_metrics.get("category_accuracy", 0.0), 4)
    delta_f1 = round(tuned_metrics.get("macro_f1", 0.0) - baseline_metrics.get("macro_f1", 0.0), 4)
    return {
        "baseline_model": baseline_metrics.get("model_id"),
        "tuned_model": tuned_metrics.get("model_id"),
        "delta_category_accuracy": delta_acc,
        "delta_macro_f1": delta_f1,
        "improved": delta_acc > 0 and delta_f1 > 0,
        "note": "Accuracy comparison only — measure GPU/API cost separately.",
    }
