"""AdvancedRetriever supporting dense, hybrid, rerank, MMR, and combined modes."""

from __future__ import annotations

import time
from typing import Any, Callable, Literal

from rag_service.advanced_retrieval.deduplication import deduplicate_documents
from rag_service.advanced_retrieval.mmr import (
    average_pairwise_similarity,
    maximal_marginal_relevance,
)
from rag_service.advanced_retrieval.reranker import two_stage_rerank
from rag_service.embeddings import embed_text
from rag_service.hybrid_retrieval.normalization import min_max_normalize
from rag_service.hybrid_retrieval.retriever import (
    DenseBackend,
    HybridRetriever,
    _get_dense_chunk_vectors,
)

AdvancedMode = Literal[
    "dense",
    "hybrid",
    "hybrid_rerank",
    "hybrid_mmr",
    "hybrid_rerank_mmr",
]


class AdvancedRetriever:
    """Two-stage retrieval combining hybrid search, cross-encoder reranking, dedupe, and MMR."""

    def search(
        self,
        query: str,
        candidate_k: int = 20,
        top_k: int = 5,
        rerank: bool = True,
        use_mmr: bool = False,
        lambda_mult: float = 0.5,
        *,
        category: str | None = None,
        deduplicate: bool = True,
        similarity_threshold: float = 0.96,
        dense_backend: DenseBackend = "qdrant",
        allow_degraded: bool = True,
        rerank_fn: Callable[..., tuple[list[dict[str, Any]], float]] | None = None,
    ) -> dict[str, Any]:
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("Search query cannot be empty.")
        if not 0.0 <= lambda_mult <= 1.0:
            raise ValueError("lambda_mult must be between 0.0 and 1.0.")
        if top_k < 1 or candidate_k < 1:
            raise ValueError("top_k and candidate_k must be at least 1.")

        total_start = time.perf_counter()

        # Stage 1: Hybrid candidate retrieval (BM25 + Dense via RRF).
        hybrid_ret = HybridRetriever()
        stage1 = hybrid_ret.search(
            clean_query,
            top_k=candidate_k,
            candidate_k=candidate_k,
            fusion_method="rrf",
            category=category,
            dense_backend=dense_backend,
            allow_degraded=allow_degraded,
        )
        candidates = stage1["results"]
        retrieval_latency_ms = stage1["latency_ms"]
        degraded = stage1["degraded"]
        degraded_reasons = [stage1["degraded_reason"]] if stage1["degraded_reason"] else []

        # Reuse stored dense chunk embeddings when available (no redundant API calls).
        chunk_vecs: dict[str, list[float]] = {}
        query_vec: list[float] | None = None
        if deduplicate or use_mmr:
            try:
                chunk_vecs = _get_dense_chunk_vectors()
                if use_mmr:
                    query_vec = embed_text(clean_query, input_type="query")
            except Exception as exc:
                degraded = True
                degraded_reasons.append(f"embeddings unavailable for dedupe/MMR: {exc}")

        dedupe_stats = None
        if deduplicate and candidates:
            candidates, dedupe_stats = deduplicate_documents(
                candidates,
                embeddings=chunk_vecs or None,
                similarity_threshold=similarity_threshold,
            )

        reranking_latency_ms = 0.0
        working = list(candidates)

        # Stage 2a: Cross-encoder reranking.
        if rerank and working:
            rr_out = two_stage_rerank(
                clean_query,
                working,
                top_k=len(working) if use_mmr else top_k,
                allow_degraded=allow_degraded,
                rerank_fn=rerank_fn,
            )
            working = rr_out["results"]
            reranking_latency_ms = rr_out["reranking_latency_ms"]
            if rr_out["degraded"]:
                degraded = True
                degraded_reasons.append(rr_out["degraded_reason"])
        else:
            for rank, item in enumerate(working, start=1):
                item.setdefault("original_rank", item.get("final_rank", rank))
                item.setdefault("original_score", item.get("fusion_score"))
                item.setdefault("rerank_score", None)
                item["final_rank"] = rank

        # Stage 2b: MMR diversity selection (using normalized reranker scores when available).
        if use_mmr and working and chunk_vecs and query_vec is not None:
            docs_with_vecs = [d for d in working if d.get("chunk_id") in chunk_vecs]
            if docs_with_vecs:
                doc_embs = [chunk_vecs[d["chunk_id"]] for d in docs_with_vecs]
                has_rr = all(d.get("rerank_score") is not None for d in docs_with_vecs)
                rel_scores = (
                    min_max_normalize([float(d["rerank_score"]) for d in docs_with_vecs])
                    if has_rr
                    else None
                )
                mmr_selected = maximal_marginal_relevance(
                    query_vec,
                    doc_embs,
                    top_k=top_k,
                    lambda_mult=lambda_mult,
                    relevance_scores=rel_scores,
                )
                final_results: list[dict[str, Any]] = []
                for rank, sel in enumerate(mmr_selected, start=1):
                    item = dict(docs_with_vecs[sel["index"]])
                    item["relevance"] = sel["relevance"]
                    item["redundancy"] = sel["redundancy"]
                    item["mmr_score"] = sel["mmr_score"]
                    item["final_rank"] = rank
                    final_results.append(item)
                working = final_results
            else:
                working = working[:top_k]
        else:
            working = working[:top_k]

        selected_embs = [chunk_vecs[d["chunk_id"]] for d in working if d.get("chunk_id") in chunk_vecs]
        total_latency_ms = round((time.perf_counter() - total_start) * 1000, 3)

        return {
            "query": clean_query,
            "candidate_k": candidate_k,
            "top_k": top_k,
            "rerank": rerank,
            "use_mmr": use_mmr,
            "lambda_mult": lambda_mult,
            "degraded": degraded,
            "degraded_reason": "; ".join(degraded_reasons) if degraded_reasons else None,
            "retrieval_latency_ms": retrieval_latency_ms,
            "reranking_latency_ms": reranking_latency_ms,
            "total_latency_ms": total_latency_ms,
            "avg_pairwise_similarity": average_pairwise_similarity(selected_embs),
            "dedupe_stats": dedupe_stats,
            "results": working,
        }


def compare_advanced_modes(
    query: str,
    *,
    candidate_k: int = 20,
    top_k: int = 5,
    lambda_mult: float = 0.5,
    dense_backend: DenseBackend = "qdrant",
    rerank_fn: Callable[..., tuple[list[dict[str, Any]], float]] | None = None,
) -> dict[str, Any]:
    """Compare all 5 modes: dense, hybrid, hybrid+rerank, hybrid+mmr, hybrid+rerank+mmr."""
    adv = AdvancedRetriever()
    hyb = HybridRetriever()
    return {
        "query": query.strip(),
        "modes": {
            "dense": hyb.search(query, top_k=top_k, candidate_k=candidate_k, fusion_method="dense", dense_backend=dense_backend),
            "hybrid": adv.search(query, candidate_k=candidate_k, top_k=top_k, rerank=False, use_mmr=False, dense_backend=dense_backend),
            "hybrid_rerank": adv.search(query, candidate_k=candidate_k, top_k=top_k, rerank=True, use_mmr=False, dense_backend=dense_backend, rerank_fn=rerank_fn),
            "hybrid_mmr": adv.search(query, candidate_k=candidate_k, top_k=top_k, rerank=False, use_mmr=True, lambda_mult=lambda_mult, dense_backend=dense_backend),
            "hybrid_rerank_mmr": adv.search(query, candidate_k=candidate_k, top_k=top_k, rerank=True, use_mmr=True, lambda_mult=lambda_mult, dense_backend=dense_backend, rerank_fn=rerank_fn),
        },
    }
