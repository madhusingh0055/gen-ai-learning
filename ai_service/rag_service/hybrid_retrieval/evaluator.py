"""Hybrid retrieval evaluation with Precision@K, Recall@K, Hit@K, MRR, and nDCG@K.

Uses separate **tuning** and **evaluation** query sets so fusion parameters
aren't overfit to the test metrics.
"""

from __future__ import annotations

import math
import time
from typing import Any

from rag_service.hybrid_retrieval.retriever import HybridRetriever

# Separate tuning split (for inspecting alpha / rrf_k / candidate_k)
TUNING_DATASET: list[dict[str, Any]] = [
    {"query": "PAY-102", "relevant_docs": {"D007", "D004"}},
    {"query": "My money was deducted twice", "relevant_docs": {"D001", "D004", "D007"}},
    {"query": "ERR-401 unable to access account", "relevant_docs": {"D007", "D005"}},
    {"query": "CloudDesk Pro subscription cancellation", "relevant_docs": {"D002", "D006"}},
    {"query": "refund for duplicate transaction", "relevant_docs": {"D001", "D004", "D007"}},
]

# Held-out evaluation split (reusing Session 15 queries + mixed lexical/semantic)
EVAL_DATASET: list[dict[str, Any]] = [
    {"query": "ERR-503 service unavailable", "relevant_docs": {"D007"}},
    {"query": "PAY-103 payment timeout", "relevant_docs": {"D007"}},
    {"query": "PLAN-PRO PLAN-ENT", "relevant_docs": {"D007"}},
    {"query": "desktop release v4.2.1", "relevant_docs": {"D007"}},
    {"query": "standard refund 30 days", "relevant_docs": {"D001"}},
    {"query": "refund processing timeline 5 to 10 business days", "relevant_docs": {"D001"}},
    {"query": "duplicate payment pay_003 pay_004", "relevant_docs": {"D001", "D004", "D007"}},
    {"query": "upgrade from Free to Pro prorated", "relevant_docs": {"D002"}},
    {"query": "downgrade next billing cycle", "relevant_docs": {"D002", "D001"}},
    {"query": "desktop app keeps crashing cache", "relevant_docs": {"D003"}},
    {"query": "account locked 15 minutes failed login", "relevant_docs": {"D003"}},
    {"query": "mobile app sync refreshing", "relevant_docs": {"D003"}},
    {"query": "cryptocurrency payments accepted", "relevant_docs": {"D004"}},
    {"query": "failed payment retries three times seven days", "relevant_docs": {"D004"}},
    {"query": "forgot password reset link 30 minutes", "relevant_docs": {"D005"}},
    {"query": "two-factor authentication 2FA TOTP", "relevant_docs": {"D005"}},
    {"query": "Enterprise SSO 99.9% uptime SLA", "relevant_docs": {"D006"}},
    {"query": "PAY-102 money deducted twice", "relevant_docs": {"D007", "D004", "D001"}},
    {"query": "how do I recover my credentials", "relevant_docs": {"D005"}},
    {"query": "application will not open crashing", "relevant_docs": {"D003"}},
]


def _ndcg_at_k(ranked_doc_ids: list[str], relevant: set[str], k: int) -> float:
    """Binary-relevance nDCG@K measuring both relevance and rank position."""
    dcg = 0.0
    for rank, did in enumerate(ranked_doc_ids[:k], start=1):
        if did in relevant:
            dcg += 1.0 / math.log2(rank + 1.0)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 1.0) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_method(
    dataset: list[dict[str, Any]],
    search_fn: Any,
    *,
    name: str,
    k: int = 5,
) -> dict[str, Any]:
    precisions: list[float] = []
    recalls: list[float] = []
    hits: list[float] = []
    mrrs: list[float] = []
    ndcgs: list[float] = []

    start = time.perf_counter()
    for row in dataset:
        relevant = row["relevant_docs"]
        res = search_fn(row["query"])
        ranked_docs: list[str] = []
        for item in res["results"]:
            did = item["document_id"]
            if did not in ranked_docs:
                ranked_docs.append(did)
        top_docs = ranked_docs[:k]
        matched = set(top_docs) & relevant

        precisions.append(len(matched) / max(1, len(top_docs)))
        recalls.append(len(matched) / len(relevant))
        hits.append(1.0 if matched else 0.0)
        ndcgs.append(_ndcg_at_k(top_docs, relevant, k))
        rr = 0.0
        for rank, did in enumerate(top_docs, start=1):
            if did in relevant:
                rr = 1.0 / rank
                break
        mrrs.append(rr)

    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    n = len(dataset)
    return {
        "method": name,
        "k": k,
        "queries": n,
        "precision_at_k": round(sum(precisions) / n, 4),
        "recall_at_k": round(sum(recalls) / n, 4),
        "hit_rate_at_k": round(sum(hits) / n, 4),
        "mrr": round(sum(mrrs) / n, 4),
        "ndcg_at_k": round(sum(ndcgs) / n, 4),
        "total_ms": elapsed_ms,
        "avg_ms": round(elapsed_ms / n, 3),
    }


def run_evaluation_suite(
    *,
    k: int = 5,
    dense_backend: str = "numpy",
) -> dict[str, Any]:
    """Compare sparse, dense, weighted, RRF, and weighted_rrf on eval split."""
    hr = HybridRetriever()
    return {
        "eval": [
            evaluate_method(EVAL_DATASET, lambda q: hr.search(q, top_k=k, fusion_method="sparse", dense_backend=dense_backend), name="bm25", k=k),
            evaluate_method(EVAL_DATASET, lambda q: hr.search(q, top_k=k, fusion_method="dense", dense_backend=dense_backend), name="dense", k=k),
            evaluate_method(EVAL_DATASET, lambda q: hr.search(q, top_k=k, fusion_method="weighted", alpha=0.5, dense_backend=dense_backend), name="weighted_0.5", k=k),
            evaluate_method(EVAL_DATASET, lambda q: hr.search(q, top_k=k, fusion_method="rrf", rrf_k=60, dense_backend=dense_backend), name="rrf_k60", k=k),
            evaluate_method(EVAL_DATASET, lambda q: hr.search(q, top_k=k, fusion_method="weighted_rrf", rrf_k=60, bm25_weight=1.5, dense_weight=1.0, dense_backend=dense_backend), name="weighted_rrf", k=k),
        ]
    }
