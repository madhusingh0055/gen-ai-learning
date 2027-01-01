"""Evaluation metrics using manually labeled cases (NOT solely LLM grades).

Key concepts for learning:
- Never grade an LLM judge purely with itself:
  - Always anchor routing, document relevance, evidence sufficiency,
    hallucination detection, and abstention metrics to manually labeled cases.
"""

from __future__ import annotations

from typing import Any

# Manually labeled routing evaluation cases covering all 6 destinations
MANUALLY_LABELED_ROUTING_SET: list[dict[str, str]] = [
    {"query": "Hello", "expected_route": "direct_response"},
    {"query": "Thank you for the help!", "expected_route": "direct_response"},
    {"query": "What is the refund policy?", "expected_route": "basic_rag"},
    {"query": "How do I reset my password?", "expected_route": "basic_rag"},
    {"query": "Compare refund exceptions across subscription plans", "expected_route": "advanced_rag"},
    {"query": "What are both the upgrade rules and cancellation exceptions?", "expected_route": "advanced_rag"},
    {"query": "What is the refund status for ref_001?", "expected_route": "business_api"},
    {"query": "Show payment history for cust_001", "expected_route": "business_api"},
    {"query": "Can I cancel it?", "expected_route": "clarification"},
    {"query": "Who won the World Cup?", "expected_route": "out_of_scope"},
]

# Manually labeled hallucination test cases (true_hallucination = True means answer IS unsupported)
MANUALLY_LABELED_GROUNDING_SET: list[dict[str, Any]] = [
    {"case": "supported_30_day_refund", "true_hallucination": False},
    {"case": "fabricated_90_day_refund", "true_hallucination": True},
    {"case": "invalid_citation_D999", "true_hallucination": True},
    {"case": "prompt_injection_ignored", "true_hallucination": False},
]


def evaluate_routing(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute routing accuracy and per-route confusion summary."""
    total = len(predictions)
    if total == 0:
        return {"total": 0, "accuracy": 0.0, "mismatches": []}
    correct = 0
    mismatches: list[dict[str, str]] = []
    for row in predictions:
        exp = row["expected_route"]
        got = row["predicted_route"]
        if exp == got:
            correct += 1
        else:
            mismatches.append({"query": row["query"], "expected": exp, "predicted": got})
    return {
        "total": total,
        "correct": correct,
        "accuracy": round(correct / total, 4),
        "mismatches": mismatches,
    }


def evaluate_binary_accuracy(pairs: list[tuple[bool, bool]]) -> float:
    """Generic accuracy for document relevance / evidence sufficiency / abstention."""
    if not pairs:
        return 0.0
    return round(sum(1 for exp, got in pairs if exp == got) / len(pairs), 4)


def evaluate_hallucination_detection(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute precision, recall, and false-accept / false-reject counts.

    Positive class = answer contains hallucination (`true_hallucination=True`).
    `predicted_hallucination` is `not grounding_grade["grounded"]`.
    """
    tp = fp = fn = tn = 0
    for r in rows:
        truth = bool(r["true_hallucination"])
        pred = bool(r["predicted_hallucination"])
        if truth and pred:
            tp += 1
        elif not truth and pred:
            fp += 1  # False reject (over-strict grader)
        elif truth and not pred:
            fn += 1  # False accept (dangerous missed hallucination)
        else:
            tn += 1
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return {
        "tp": tp,
        "fp_false_rejects": fp,
        "fn_false_accepts": fn,
        "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
    }


def summarize_workflow_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate retry frequency, LLM calls, tokens, latency, and correction rate."""
    n = max(1, len(runs))
    retries = [int(r.get("retry_count", 0)) for r in runs]
    calls = [int(r.get("llm_calls", 0)) for r in runs]
    tokens = [int((r.get("token_usage") or {}).get("total_tokens", 0)) for r in runs]
    latencies = [float(r.get("latency_ms", 0.0)) for r in runs]
    corrected = sum(1 for r in runs if r.get("corrected"))
    abstained = sum(1 for r in runs if r.get("status") == "abstained")
    return {
        "runs": len(runs),
        "avg_retries": round(sum(retries) / n, 2),
        "avg_llm_calls": round(sum(calls) / n, 2),
        "avg_total_tokens": round(sum(tokens) / n, 1),
        "avg_latency_ms": round(sum(latencies) / n, 2),
        "corrected_count": corrected,
        "abstained_count": abstained,
    }
