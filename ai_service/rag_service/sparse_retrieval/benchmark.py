"""20-question retrieval evaluation (Precision@K, Recall@K, Hit Rate@K, MRR)
and BM25 (k1, b) parameter experiments.
"""

from __future__ import annotations

import time
from typing import Any

from rag_service.sparse_retrieval.retriever import (
    _chunk_keyword_search,
    ensure_sparse_indexes,
    search_bm25,
    search_tfidf,
)

# 20 evaluation queries mapped to expected relevant source document IDs (D001..D007).
EVAL_DATASET: list[dict[str, Any]] = [
    {"query": "ERR-401", "relevant_docs": {"D007"}},
    {"query": "ERR-503 service unavailable", "relevant_docs": {"D007"}},
    {"query": "PAY-102 duplicate transaction", "relevant_docs": {"D007", "D004"}},
    {"query": "PAY-103 payment timeout", "relevant_docs": {"D007"}},
    {"query": "PLAN-PRO PLAN-ENT", "relevant_docs": {"D007"}},
    {"query": "desktop release v4.2.1", "relevant_docs": {"D007"}},
    {"query": "standard refund 30 days", "relevant_docs": {"D001"}},
    {"query": "refund processing timeline 5 to 10 business days", "relevant_docs": {"D001"}},
    {"query": "duplicate payment pay_003 pay_004", "relevant_docs": {"D001", "D004", "D007"}},
    {"query": "cancel subscription before renewal", "relevant_docs": {"D002"}},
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
]


def evaluate_retriever(name: str, search_fn: Any, *, k: int = 3) -> dict[str, Any]:
    """Compute Precision@K, Recall@K, Hit Rate@K, MRR, and avg latency."""
    precisions: list[float] = []
    recalls: list[float] = []
    hits: list[float] = []
    reciprocal_ranks: list[float] = []

    start = time.perf_counter()
    for row in EVAL_DATASET:
        relevant = row["relevant_docs"]
        results = search_fn(row["query"], top_k=k)
        # Deduplicate retrieved document_ids preserving rank order
        seen_docs: list[str] = []
        for r in results:
            did = r["document_id"]
            if did not in seen_docs:
                seen_docs.append(did)

        retrieved_set = set(seen_docs[:k])
        matched = retrieved_set & relevant

        precisions.append(len(matched) / max(1, len(seen_docs[:k])))
        recalls.append(len(matched) / len(relevant))
        hits.append(1.0 if matched else 0.0)

        rr = 0.0
        for rank, did in enumerate(seen_docs[:k], start=1):
            if did in relevant:
                rr = 1.0 / rank
                break
        reciprocal_ranks.append(rr)

    total_ms = round((time.perf_counter() - start) * 1000, 2)
    n = len(EVAL_DATASET)
    return {
        "retriever": name,
        "k": k,
        "queries": n,
        "precision_at_k": round(sum(precisions) / n, 4),
        "recall_at_k": round(sum(recalls) / n, 4),
        "hit_rate_at_k": round(sum(hits) / n, 4),
        "mrr": round(sum(reciprocal_ranks) / n, 4),
        "total_retrieval_ms": total_ms,
        "avg_retrieval_ms": round(total_ms / n, 3),
    }


def run_all_benchmarks(*, k: int = 3) -> dict[str, Any]:
    index_ms = ensure_sparse_indexes(force_rebuild=True)
    return {
        "index_build_ms": index_ms,
        "metrics": [
            evaluate_retriever("keyword", _chunk_keyword_search, k=k),
            evaluate_retriever("tfidf", search_tfidf, k=k),
            evaluate_retriever("bm25", lambda q, top_k: search_bm25(q, top_k=top_k, k1=1.5, b=0.75), k=k),
        ],
    }


def run_bm25_parameter_sweep(query: str = "ERR-401 duplicate payment") -> dict[str, Any]:
    """Sweep k1 and b values and observe top-1 score/ranking behavior."""
    ensure_sparse_indexes()
    k1_results = []
    for k1 in (0.5, 1.2, 1.5, 2.0, 3.0):
        hits = search_bm25(query, top_k=3, k1=k1, b=0.75)
        k1_results.append({"k1": k1, "b": 0.75, "top": [(h["chunk_id"], h["score"]) for h in hits]})

    b_results = []
    for b in (0.0, 0.25, 0.5, 0.75, 1.0):
        hits = search_bm25(query, top_k=3, k1=1.5, b=b)
        b_results.append({"k1": 1.5, "b": b, "top": [(h["chunk_id"], h["score"]) for h in hits]})

    return {"query": query, "k1_sweep": k1_results, "b_sweep": b_results}
