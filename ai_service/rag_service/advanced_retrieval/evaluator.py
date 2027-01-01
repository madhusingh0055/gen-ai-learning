"""Evaluation metrics for two-stage retrieval, reranking, diversity, and dedupe."""

from __future__ import annotations

import hashlib
from typing import Any

from rag_service.advanced_retrieval.mmr import average_pairwise_similarity
from rag_service.hybrid_retrieval.evaluator import EVAL_DATASET, _ndcg_at_k
from rag_service.ingestion.chunkers import estimate_token_count


def compute_duplicate_rate(results: list[dict[str, Any]]) -> float:
    """Fraction of retrieved chunks sharing exact normalized text."""
    if not results:
        return 0.0
    hashes = [
        hashlib.sha256(" ".join(r.get("content", "").lower().split()).encode("utf-8")).hexdigest()
        for r in results
    ]
    unique = len(set(hashes))
    return round((len(hashes) - unique) / len(hashes), 4)


def evaluate_advanced_results(
    query_results: list[dict[str, Any]],
    *,
    dataset: list[dict[str, Any]] = EVAL_DATASET,
    k: int = 5,
    embeddings: dict[str, list[float]] | None = None,
) -> dict[str, Any]:
    """Compute P@K, R@K, MRR, nDCG@K, pairwise similarity, duplicate rate, and tokens."""
    precisions: list[float] = []
    recalls: list[float] = []
    mrrs: list[float] = []
    ndcgs: list[float] = []
    pair_sims: list[float] = []
    dup_rates: list[float] = []
    context_tokens: list[int] = []

    for row, res in zip(dataset, query_results):
        relevant = row["relevant_docs"]
        items = res["results"][:k]
        ranked_docs: list[str] = []
        for it in items:
            did = it["document_id"]
            if did not in ranked_docs:
                ranked_docs.append(did)
        matched = set(ranked_docs) & relevant
        precisions.append(len(matched) / max(1, len(ranked_docs)))
        recalls.append(len(matched) / len(relevant))
        ndcgs.append(_ndcg_at_k(ranked_docs, relevant, k))
        rr = 0.0
        for rank, did in enumerate(ranked_docs, start=1):
            if did in relevant:
                rr = 1.0 / rank
                break
        mrrs.append(rr)
        dup_rates.append(compute_duplicate_rate(items))
        context_tokens.append(sum(estimate_token_count(it.get("content", "")) for it in items))
        if embeddings:
            vecs = [embeddings[it["chunk_id"]] for it in items if it.get("chunk_id") in embeddings]
            pair_sims.append(average_pairwise_similarity(vecs))

    n = max(1, len(dataset))
    return {
        "k": k,
        "precision_at_k": round(sum(precisions) / n, 4),
        "recall_at_k": round(sum(recalls) / n, 4),
        "mrr": round(sum(mrrs) / n, 4),
        "ndcg_at_k": round(sum(ndcgs) / n, 4),
        "avg_pairwise_similarity": round(sum(pair_sims) / len(pair_sims), 4) if pair_sims else None,
        "avg_duplicate_rate": round(sum(dup_rates) / n, 4),
        "avg_context_tokens_est": round(sum(context_tokens) / n, 1),
    }
