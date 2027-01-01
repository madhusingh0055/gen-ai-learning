"""Unified AdvancedIndexingRetriever and architecture comparison helper."""

from __future__ import annotations

import time
from typing import Any, Callable, Literal

from rag_service.advanced_indexing.contextual_retrieval import contextual_search
from rag_service.advanced_indexing.document_store import MAX_EXPANDED_CONTEXT_CHARS, clip_context
from rag_service.advanced_indexing.hierarchical import hierarchical_search
from rag_service.advanced_indexing.multi_vector import AggregationMode, multi_vector_search
from rag_service.advanced_indexing.parent_child import parent_child_search
from rag_service.advanced_indexing.sentence_window import sentence_window_search
from rag_service.advanced_indexing.small_to_big import flat_chunk_search, small_to_big_search
from rag_service.context_builder import build_context
from rag_service.generator import generate_answer
from rag_service.pipeline import validate_citations

ArchitectureStrategy = Literal[
    "flat",
    "parent_child",
    "small_to_big",
    "sentence_window",
    "contextual",
    "multi_vector",
    "hierarchical",
]

SUPPORTED_STRATEGIES: tuple[str, ...] = (
    "flat",
    "parent_child",
    "small_to_big",
    "sentence_window",
    "contextual",
    "multi_vector",
    "hierarchical",
)


class AdvancedIndexingRetriever:
    """Dispatch retrieval across all 7 indexing architectures with a uniform contract."""

    def search(
        self,
        query: str,
        strategy: str = "parent_child",
        top_k: int = 5,
        *,
        expansion_size: int = 1,
        window_size: int = 2,
        representation_types: list[str] | None = None,
        aggregation: AggregationMode = "max",
        top_docs: int = 3,
        top_sections: int = 5,
        allow_flat_fallback: bool = True,
        backend: str = "qdrant",
        embed_query_fn: Callable[[str], list[float]] | None = None,
    ) -> dict[str, Any]:
        if strategy not in SUPPORTED_STRATEGIES:
            raise ValueError(
                f"Unsupported strategy '{strategy}'. Allowed: {list(SUPPORTED_STRATEGIES)}."
            )
        if strategy == "flat":
            return flat_chunk_search(
                query, top_k=top_k, backend=backend, embed_query_fn=embed_query_fn
            )
        if strategy == "parent_child":
            return parent_child_search(
                query, top_k=top_k, backend=backend, embed_query_fn=embed_query_fn
            )
        if strategy == "small_to_big":
            return small_to_big_search(
                query,
                top_k=top_k,
                expansion_size=expansion_size,
                backend=backend,
                embed_query_fn=embed_query_fn,
            )
        if strategy == "sentence_window":
            return sentence_window_search(
                query,
                top_k=top_k,
                window_size=window_size,
                backend=backend,
                embed_query_fn=embed_query_fn,
            )
        if strategy == "contextual":
            return contextual_search(
                query, top_k=top_k, backend=backend, embed_query_fn=embed_query_fn
            )
        if strategy == "multi_vector":
            return multi_vector_search(
                query,
                top_k=top_k,
                representation_types=representation_types,
                aggregation=aggregation,
                backend=backend,
                embed_query_fn=embed_query_fn,
            )
        return hierarchical_search(
            query,
            top_k=top_k,
            top_docs=top_docs,
            top_sections=top_sections,
            allow_flat_fallback=allow_flat_fallback,
            backend=backend,
            embed_query_fn=embed_query_fn,
        )

    def run_rag(
        self,
        question: str,
        strategy: str = "parent_child",
        top_k: int = 5,
        *,
        expansion_size: int = 1,
        window_size: int = 2,
        representation_types: list[str] | None = None,
        aggregation: AggregationMode = "max",
        max_context_chars: int = MAX_EXPANDED_CONTEXT_CHARS,
        backend: str = "qdrant",
        embed_query_fn: Callable[[str], list[float]] | None = None,
    ) -> dict[str, Any]:
        """Retrieve authoritative original evidence and generate a cited RAG answer."""
        ret = self.search(
            question,
            strategy=strategy,
            top_k=top_k,
            expansion_size=expansion_size,
            window_size=window_size,
            representation_types=representation_types,
            aggregation=aggregation,
            backend=backend,
            embed_query_fn=embed_query_fn,
        )
        # Only authoritative original content is supplied to the generator.
        context_docs = [
            {
                "document_id": item["document_id"],
                "title": item.get("parent_id") or item.get("chunk_id") or item.get("section", ""),
                "category": item.get("category", ""),
                "content": clip_context(item.get("content", ""), max_context_chars)[0],
                "score": item.get("score", 0.0),
            }
            for item in ret["results"]
        ]
        context, included = build_context(context_docs, max_chars=max_context_chars)
        if not included:
            return {
                "strategy": strategy,
                "answer": "I could not find sufficient information in the CloudDesk knowledge base to answer that question.",
                "sources": [],
                "cited_sources": [],
                "unsupported_citations": [],
                "retrieval_latency_ms": ret["latency_ms"],
                "generation_latency_ms": 0.0,
                "total_latency_ms": ret["latency_ms"],
                "context_chars": 0,
                "context_tokens_est": 0,
                "token_usage": None,
            }

        answer, gen_meta = generate_answer(question, context)
        cit = validate_citations(answer, included)
        return {
            "strategy": strategy,
            "answer": answer,
            "sources": ret["results"],
            "retrieved_children": ret.get("retrieved_children", []),
            "cited_sources": cit["cited_sources"],
            "unsupported_citations": cit["unsupported_citations"],
            "retrieval_latency_ms": ret["latency_ms"],
            "generation_latency_ms": gen_meta["generation_time_ms"],
            "total_latency_ms": round(ret["latency_ms"] + gen_meta["generation_time_ms"], 2),
            "context_chars": ret["context_chars"],
            "context_tokens_est": ret["context_tokens_est"],
            "redundancy": ret["redundancy"],
            "token_usage": gen_meta["token_usage"],
        }


def compare_architectures(
    query: str,
    *,
    top_k: int = 5,
    strategies: list[str] | None = None,
    expansion_size: int = 1,
    window_size: int = 2,
    backend: str = "qdrant",
    embed_query_fn: Callable[[str], list[float]] | None = None,
) -> dict[str, Any]:
    """Run multiple indexing architectures on the same query for side-by-side comparison."""
    selected = strategies or list(SUPPORTED_STRATEGIES)
    retriever = AdvancedIndexingRetriever()
    start = time.perf_counter()
    comparison: list[dict[str, Any]] = []

    for strat in selected:
        try:
            res = retriever.search(
                query,
                strategy=strat,
                top_k=top_k,
                expansion_size=expansion_size,
                window_size=window_size,
                backend=backend,
                embed_query_fn=embed_query_fn,
            )
            doc_ids: list[str] = []
            for item in res["results"]:
                did = item.get("document_id")
                if did and did not in doc_ids:
                    doc_ids.append(did)
            comparison.append(
                {
                    "strategy": strat,
                    "status": "ok",
                    "result_count": len(res["results"]),
                    "document_ids": doc_ids,
                    "stored_vectors": res.get("stored_vectors", 0),
                    "context_chars": res["context_chars"],
                    "context_tokens_est": res["context_tokens_est"],
                    "redundancy": res["redundancy"],
                    "latency_ms": res["latency_ms"],
                    "used_fallback": res.get("used_fallback"),
                }
            )
        except Exception as exc:
            comparison.append(
                {
                    "strategy": strat,
                    "status": "error",
                    "error": str(exc),
                }
            )

    return {
        "query": query.strip(),
        "top_k": top_k,
        "backend": backend,
        "total_latency_ms": round((time.perf_counter() - start) * 1000, 2),
        "architectures": comparison,
    }
