"""Retrieval metric tests (binary vs graded relevance & no-relevant-doc handling)."""

from __future__ import annotations

from evaluation.metrics.retrieval import (
    average_precision,
    evaluate_retrieval_batch,
    hit_rate_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_retrieval_metrics_and_no_relevant_docs() -> None:
    assert precision_at_k(["D1", "D2", "D3"], {"D1", "D3"}, 2) == 0.5
    assert recall_at_k(["D1", "D2", "D3"], {"D1", "D3"}, 2) == 0.5
    assert hit_rate_at_k(["D9", "D1"], {"D1"}, 2) == 1.0
    assert reciprocal_rank(["D9", "D1"], {"D1"}) == 0.5
    assert average_precision(["D1", "D9", "D3"], {"D1", "D3"}) == 0.8333

    # Graded relevance: ideal ranking gets NDCG=1.0
    assert ndcg_at_k(["D1", "D2"], {"D1": 3, "D2": 1}, 2) == 1.0
    assert ndcg_at_k(["D2", "D1"], {"D1": 3, "D2": 1}, 2) < 1.0

    # Queries with no relevant docs return None instead of crashing or inflating scores
    assert precision_at_k(["D1"], set(), 3) is None
    assert ndcg_at_k(["D1"], {}, 3) is None

    batch = evaluate_retrieval_batch(
        [
            {"retrieved": ["D1", "D2"], "relevant": ["D1"], "grades": {"D1": 3}},
            {"retrieved": [], "relevant": [], "grades": {}},
        ],
        k=2,
    )
    assert batch["queries_without_relevant_docs"] == 1
    assert batch["mrr"] == 1.0
