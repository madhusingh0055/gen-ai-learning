"""Retrieval evaluation metrics (Precision@K, Recall@K, Hit@K, MRR, MAP, NDCG@K).

Binary vs. Graded relevance:
- Binary relevance: doc is either relevant (1) or not (0) — used by Precision, Recall, Hit, MRR, MAP.
- Graded relevance: doc has ordinal scores (e.g. 0..3) — used by NDCG@K so ranking a 3-star doc
  above a 1-star doc scores higher.
"""

from __future__ import annotations

import math
from typing import Any


def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float | None:
    if k <= 0:
        return 0.0
    if not relevant:
        return None  # Explicitly undefined for queries with zero relevant docs
    top = retrieved[:k]
    return round(sum(1 for d in top if d in relevant) / k, 4)


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float | None:
    if not relevant:
        return None
    top = retrieved[:k]
    return round(sum(1 for d in top if d in relevant) / len(relevant), 4)


def hit_rate_at_k(retrieved: list[str], relevant: set[str], k: int) -> float | None:
    if not relevant:
        return None
    return 1.0 if any(d in relevant for d in retrieved[:k]) else 0.0


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float | None:
    if not relevant:
        return None
    for idx, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return round(1.0 / idx, 4)
    return 0.0


def average_precision(retrieved: list[str], relevant: set[str]) -> float | None:
    if not relevant:
        return None
    hits = 0
    total = 0.0
    for idx, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            hits += 1
            total += hits / idx
    return round(total / len(relevant), 4)


def ndcg_at_k(retrieved: list[str], relevance_grades: dict[str, int], k: int) -> float | None:
    if not relevance_grades or max(relevance_grades.values(), default=0) <= 0:
        return None
    top = retrieved[:k]
    dcg = sum((2 ** relevance_grades.get(d, 0) - 1) / math.log2(i + 2) for i, d in enumerate(top))
    ideal_grades = sorted(relevance_grades.values(), reverse=True)[:k]
    idcg = sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(ideal_grades))
    return round(dcg / idcg, 4) if idcg > 0 else None


def evaluate_retrieval_batch(
    results: list[dict[str, Any]],
    *,
    k: int = 3,
) -> dict[str, Any]:
    """Compute aggregate metrics across queries, excluding no-relevant-doc queries cleanly."""
    def _mean(vals: list[float | None]) -> float | None:
        clean = [v for v in vals if v is not None]
        return round(sum(clean) / len(clean), 4) if clean else None

    return {
        "k": k,
        "query_count": len(results),
        "precision_at_k": _mean([precision_at_k(r["retrieved"], set(r["relevant"]), k) for r in results]),
        "recall_at_k": _mean([recall_at_k(r["retrieved"], set(r["relevant"]), k) for r in results]),
        "hit_rate_at_k": _mean([hit_rate_at_k(r["retrieved"], set(r["relevant"]), k) for r in results]),
        "mrr": _mean([reciprocal_rank(r["retrieved"], set(r["relevant"])) for r in results]),
        "map": _mean([average_precision(r["retrieved"], set(r["relevant"])) for r in results]),
        "ndcg_at_k": _mean([ndcg_at_k(r["retrieved"], r.get("grades", {d: 1 for d in r["relevant"]}), k) for r in results]),
        "queries_without_relevant_docs": sum(1 for r in results if not r["relevant"]),
    }
