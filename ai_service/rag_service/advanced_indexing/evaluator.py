"""Evaluation metrics for comparing advanced document indexing architectures.

Uses consistent source-level (`document_id`) relevance labels from `EVAL_DATASET`
so architectures with completely different chunk boundaries (sentences vs.
400-char chunks vs. 2000-char parents) are compared fairly.
"""

from __future__ import annotations

from typing import Any

from rag_service.advanced_indexing.document_store import compute_text_redundancy
from rag_service.hybrid_retrieval.evaluator import EVAL_DATASET, _ndcg_at_k
from rag_service.ingestion.chunkers import estimate_token_count


def _score_ranked_docs(
    ranked_docs: list[str],
    relevant: set[str],
    k: int,
) -> tuple[float, float, float, float]:
    top_docs = ranked_docs[:k]
    matched = set(top_docs) & relevant
    precision = len(matched) / max(1, len(top_docs))
    recall = len(matched) / max(1, len(relevant))
    ndcg = _ndcg_at_k(top_docs, relevant, k)
    rr = 0.0
    for rank, did in enumerate(top_docs, start=1):
        if did in relevant:
            rr = 1.0 / rank
            break
    return precision, recall, rr, ndcg


def _unique_doc_ids(items: list[dict[str, Any]]) -> list[str]:
    seen: list[str] = []
    for it in items:
        did = it.get("document_id")
        if did and did not in seen:
            seen.append(did)
    return seen


def evaluate_architecture_results(
    query_outputs: list[dict[str, Any]],
    *,
    dataset: list[dict[str, Any]] = EVAL_DATASET,
    k: int = 5,
    indexing_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate BOTH retrieved child units and final expanded context."""
    p_list, r_list, mrr_list, ndcg_list = [], [], [], []
    cp_list, cr_list, cmrr_list, cndcg_list = [], [], [], []
    redundancies, token_counts, latencies = [], [], []
    has_children = False

    for row, out in zip(dataset, query_outputs):
        relevant = row["relevant_docs"]
        final_docs = _unique_doc_ids(out.get("results", []))
        p, r, rr, ndcg = _score_ranked_docs(final_docs, relevant, k)
        p_list.append(p)
        r_list.append(r)
        mrr_list.append(rr)
        ndcg_list.append(ndcg)

        children = out.get("retrieved_children")
        if children:
            has_children = True
            cp, cr, crr, cndcg = _score_ranked_docs(_unique_doc_ids(children), relevant, k)
            cp_list.append(cp)
            cr_list.append(cr)
            cmrr_list.append(crr)
            cndcg_list.append(cndcg)

        passages = [it.get("content", "") for it in out.get("results", [])[:k]]
        redundancies.append(compute_text_redundancy(passages))
        token_counts.append(sum(estimate_token_count(t) for t in passages))
        latencies.append(float(out.get("latency_ms", 0.0)))

    n = max(1, len(query_outputs))
    summary: dict[str, Any] = {
        "k": k,
        "queries": len(query_outputs),
        "precision_at_k": round(sum(p_list) / n, 4),
        "recall_at_k": round(sum(r_list) / n, 4),
        "mrr": round(sum(mrr_list) / n, 4),
        "ndcg_at_k": round(sum(ndcg_list) / n, 4),
        "evidence_coverage": round(sum(r_list) / n, 4),
        "avg_context_redundancy": round(sum(redundancies) / n, 4),
        "avg_context_tokens_est": round(sum(token_counts) / n, 1),
        "avg_retrieval_latency_ms": round(sum(latencies) / n, 2),
    }
    if has_children and cp_list:
        cn = len(cp_list)
        summary["child_metrics"] = {
            "precision_at_k": round(sum(cp_list) / cn, 4),
            "recall_at_k": round(sum(cr_list) / cn, 4),
            "mrr": round(sum(cmrr_list) / cn, 4),
            "ndcg_at_k": round(sum(cndcg_list) / cn, 4),
        }
    if indexing_stats:
        summary["stored_vectors"] = indexing_stats.get("stored_vectors")
        summary["indexing_latency_ms"] = indexing_stats.get("indexing_latency_ms")
        summary["embedding_stats"] = indexing_stats.get("embedding_stats")
        summary["llm_calls"] = indexing_stats.get("llm_calls", 0)
    return summary
