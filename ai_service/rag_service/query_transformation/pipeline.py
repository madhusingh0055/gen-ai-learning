"""Unified QueryTransformationPipeline integrating hybrid retrieval, RRF, and RAG."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

from rag_service.advanced_retrieval.reranker import two_stage_rerank
from rag_service.context_builder import build_context
from rag_service.embeddings import embed_text
from rag_service.generator import generate_answer
from rag_service.hybrid_retrieval.retriever import (
    DenseBackend,
    HybridRetriever,
    _get_dense_chunk_vectors,
)
from rag_service.hybrid_retrieval.rrf import reciprocal_rank_fusion
from rag_service.pipeline import validate_citations
from rag_service.query_transformation.contextualizer import contextualize_query_with_meta
from rag_service.query_transformation.decomposition import decompose_query_with_meta
from rag_service.query_transformation.hyde import generate_hypothetical_document_with_meta
from rag_service.query_transformation.multi_query import generate_queries_with_meta
from rag_service.query_transformation.prompts import clip_query
from rag_service.query_transformation.query_rewriter import rewrite_query_with_meta
from rag_service.query_transformation.step_back import generate_step_back_query_with_meta
from rag_service.similarity import cosine_similarity
from rag_service.sparse_retrieval import retriever as sparse_ret

TransformStrategy = Literal[
    "original",
    "rewrite",
    "multi_query",
    "hyde",
    "step_back",
    "decomposition",
    "contextualize",
]

MAX_CONCURRENT_RETRIEVALS = 4


def _dense_search_with_vector(
    vec: list[float],
    top_k: int,
    *,
    category: str | None = None,
    dense_backend: DenseBackend = "qdrant",
) -> list[dict[str, Any]]:
    sparse_ret.ensure_sparse_indexes()
    if dense_backend == "qdrant":
        from rag_service.vector_store import search_vectors

        raw = search_vectors(vec, top_k=top_k, category=category)
        return [
            {
                "chunk_id": item.get("chunk_id") or item["document_id"],
                "document_id": item["document_id"],
                "category": item.get("category", ""),
                "content": item.get("content", ""),
                "score": float(item["score"]),
                "rank": rank,
            }
            for rank, item in enumerate(raw, start=1)
        ]

    chunk_vecs = _get_dense_chunk_vectors()
    scored = []
    for cid, dvec in chunk_vecs.items():
        ch = sparse_ret._chunk_map[cid]
        if category and ch["category"] != category:
            continue
        scored.append((cosine_similarity(vec, dvec), cid))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [
        {
            "chunk_id": cid,
            "document_id": sparse_ret._chunk_map[cid]["document_id"],
            "category": sparse_ret._chunk_map[cid]["category"],
            "content": sparse_ret._chunk_map[cid]["content"],
            "score": round(score, 6),
            "rank": rank,
        }
        for rank, (score, cid) in enumerate(scored[:top_k], start=1)
    ]


class QueryTransformationPipeline:
    """Explicitly run one query transformation strategy integrated with hybrid + RRF."""

    def transform(
        self,
        query: str,
        strategy: TransformStrategy,
        chat_history: list[dict[str, str]] | None = None,
        *,
        num_queries: int = 3,
    ) -> dict[str, Any]:
        clean = clip_query(query)
        if strategy == "original":
            return {
                "strategy": "original",
                "original_query": clean,
                "transformed_queries": [clean],
                "hypothetical_document": None,
                "verified": True,
                "latency_ms": 0.0,
                "token_usage": None,
                "fallback_used": False,
                "fallback_reason": None,
            }
        if strategy == "rewrite":
            meta = rewrite_query_with_meta(clean)
            return {
                "strategy": "rewrite",
                "original_query": clean,
                "transformed_queries": [meta["rewritten_query"]],
                "hypothetical_document": None,
                "verified": True,
                "latency_ms": meta["latency_ms"],
                "token_usage": meta["token_usage"],
                "fallback_used": meta["fallback_used"],
                "fallback_reason": meta["fallback_reason"],
            }
        if strategy == "multi_query":
            meta = generate_queries_with_meta(clean, num_queries=num_queries)
            return {
                "strategy": "multi_query",
                "original_query": clean,
                "transformed_queries": meta["all_queries"],
                "hypothetical_document": None,
                "verified": True,
                "latency_ms": meta["latency_ms"],
                "token_usage": meta["token_usage"],
                "fallback_used": meta["fallback_used"],
                "fallback_reason": meta["fallback_reason"],
            }
        if strategy == "hyde":
            meta = generate_hypothetical_document_with_meta(clean)
            return {
                "strategy": "hyde",
                "original_query": clean,
                "transformed_queries": [clean],
                "hypothetical_document": meta["hypothetical_document"],
                "verified": False,
                "warning": meta["warning"],
                "latency_ms": meta["latency_ms"],
                "token_usage": meta["token_usage"],
                "fallback_used": meta["fallback_used"],
                "fallback_reason": meta["fallback_reason"],
            }
        if strategy == "step_back":
            meta = generate_step_back_query_with_meta(clean)
            return {
                "strategy": "step_back",
                "original_query": clean,
                "transformed_queries": meta["all_queries"],
                "hypothetical_document": None,
                "verified": True,
                "latency_ms": meta["latency_ms"],
                "token_usage": meta["token_usage"],
                "fallback_used": meta["fallback_used"],
                "fallback_reason": meta["fallback_reason"],
            }
        if strategy == "decomposition":
            meta = decompose_query_with_meta(clean, max_subquestions=max(2, num_queries))
            return {
                "strategy": "decomposition",
                "original_query": clean,
                "transformed_queries": meta["subquestions"],
                "hypothetical_document": None,
                "verified": True,
                "latency_ms": meta["latency_ms"],
                "token_usage": meta["token_usage"],
                "fallback_used": meta["fallback_used"],
                "fallback_reason": meta["fallback_reason"],
            }
        if strategy == "contextualize":
            meta = contextualize_query_with_meta(clean, chat_history)
            return {
                "strategy": "contextualize",
                "original_query": clean,
                "transformed_queries": [meta["standalone_query"]],
                "hypothetical_document": None,
                "verified": True,
                "latency_ms": meta["latency_ms"],
                "token_usage": meta["token_usage"],
                "fallback_used": meta["fallback_used"],
                "fallback_reason": meta["fallback_reason"],
            }
        raise ValueError(f"Unsupported strategy: '{strategy}'.")

    def retrieve(
        self,
        query: str,
        *,
        strategy: TransformStrategy = "multi_query",
        num_queries: int = 3,
        top_k: int = 5,
        candidate_k: int = 10,
        chat_history: list[dict[str, str]] | None = None,
        rerank: bool = False,
        category: str | None = None,
        dense_backend: DenseBackend = "qdrant",
    ) -> dict[str, Any]:
        """Transform query, run bounded concurrent retrieval, fuse via RRF, optionally rerank."""
        t_info = self.transform(
            query,
            strategy=strategy,
            chat_history=chat_history,
            num_queries=num_queries,
        )
        ret_start = time.perf_counter()
        hyb = HybridRetriever()
        individual_results: dict[str, list[dict[str, Any]]] = {}
        ranked_lists: list[list[dict[str, Any]]] = []
        subquestion_coverage: dict[str, bool] | None = None

        if strategy == "hyde" and t_info.get("hypothetical_document"):
            # Compare original query vector vs. hypothetical passage vector and fuse.
            q_vec = embed_text(t_info["original_query"], input_type="query")
            h_vec = embed_text(t_info["hypothetical_document"], input_type="passage")
            orig_hits = _dense_search_with_vector(q_vec, candidate_k, category=category, dense_backend=dense_backend)
            hyde_hits = _dense_search_with_vector(h_vec, candidate_k, category=category, dense_backend=dense_backend)
            individual_results["original_embedding"] = orig_hits
            individual_results["hyde_embedding"] = hyde_hits
            ranked_lists = [orig_hits, hyde_hits]
        else:
            queries = t_info["transformed_queries"]
            with ThreadPoolExecutor(max_workers=min(MAX_CONCURRENT_RETRIEVALS, max(1, len(queries)))) as pool:
                futures = {
                    q: pool.submit(
                        hyb.search,
                        q,
                        top_k=candidate_k,
                        candidate_k=candidate_k,
                        fusion_method="rrf",
                        category=category,
                        dense_backend=dense_backend,
                    )
                    for q in queries
                }
                for q, fut in futures.items():
                    hits = fut.result()["results"]
                    formatted = [
                        {**h, "score": h["fusion_score"]} for h in hits
                    ]
                    individual_results[q] = formatted
                    ranked_lists.append(formatted)

            if strategy == "decomposition":
                subquestion_coverage = {
                    q: len(hits) > 0 for q, hits in individual_results.items()
                }

        # Deduplicate & fuse candidates using RRF.
        fused = reciprocal_rank_fusion(ranked_lists, k=60) if len(ranked_lists) > 1 else (ranked_lists[0] if ranked_lists else [])
        retrieval_latency_ms = round((time.perf_counter() - ret_start) * 1000, 2)

        rerank_degraded = False
        rerank_reason = None
        if rerank and fused:
            rr_out = two_stage_rerank(t_info["original_query"], fused, top_k=top_k)
            final_results = rr_out["results"]
            rerank_degraded = rr_out["degraded"]
            rerank_reason = rr_out["degraded_reason"]
        else:
            final_results = fused[:top_k]

        return {
            "original_query": t_info["original_query"],
            "strategy": strategy,
            "transformed_queries": t_info["transformed_queries"],
            "hypothetical_document": t_info.get("hypothetical_document"),
            "subquestion_coverage": subquestion_coverage,
            "individual_results": individual_results,
            "results": final_results,
            "transformation_latency_ms": t_info["latency_ms"],
            "retrieval_latency_ms": retrieval_latency_ms,
            "token_usage": t_info["token_usage"],
            "fallback_used": t_info["fallback_used"],
            "fallback_reason": t_info["fallback_reason"],
            "rerank_degraded": rerank_degraded,
            "rerank_reason": rerank_reason,
        }

    def run_rag(
        self,
        query: str,
        *,
        strategy: TransformStrategy = "multi_query",
        num_queries: int = 3,
        top_k: int = 5,
        candidate_k: int = 10,
        chat_history: list[dict[str, str]] | None = None,
        rerank: bool = False,
        category: str | None = None,
        dense_backend: DenseBackend = "qdrant",
    ) -> dict[str, Any]:
        """Full transformed RAG: transform -> retrieve -> RRF -> optional rerank -> answer."""
        ret = self.retrieve(
            query,
            strategy=strategy,
            num_queries=num_queries,
            top_k=top_k,
            candidate_k=candidate_k,
            chat_history=chat_history,
            rerank=rerank,
            category=category,
            dense_backend=dense_backend,
        )
        # IMPORTANT: Never include HyDE hypothetical_document in factual RAG context!
        docs = [
            {
                "document_id": item["document_id"],
                "title": item.get("chunk_id", item["document_id"]),
                "category": item.get("category", ""),
                "content": item["content"],
                "score": item.get("rerank_score") or item.get("fusion_score") or item.get("score", 0.0),
            }
            for item in ret["results"]
        ]
        context, included = build_context(docs)
        if not included:
            return {
                **ret,
                "answer": "I could not find sufficient information in the CloudDesk knowledge base to answer that question.",
                "cited_sources": [],
                "unsupported_citations": [],
                "generation_time_ms": 0.0,
                "generation_token_usage": None,
            }

        answer, gen_meta = generate_answer(ret["original_query"], context)
        cit = validate_citations(answer, included)
        return {
            **ret,
            "answer": answer,
            "cited_sources": cit["cited_sources"],
            "unsupported_citations": cit["unsupported_citations"],
            "generation_time_ms": gen_meta["generation_time_ms"],
            "generation_token_usage": gen_meta["token_usage"],
        }


def compare_strategies(
    query: str,
    *,
    strategies: list[TransformStrategy] | None = None,
    num_queries: int = 3,
    top_k: int = 5,
    dense_backend: DenseBackend = "qdrant",
) -> dict[str, Any]:
    """Compare retrieval outputs, latency, and tokens across query strategies."""
    chosen = strategies or ["original", "rewrite", "multi_query", "hyde", "step_back", "decomposition"]
    pipe = QueryTransformationPipeline()
    results = {
        strat: pipe.retrieve(
            query,
            strategy=strat,
            num_queries=num_queries,
            top_k=top_k,
            dense_backend=dense_backend,
        )
        for strat in chosen
    }
    return {"query": query.strip(), "strategies": results}
