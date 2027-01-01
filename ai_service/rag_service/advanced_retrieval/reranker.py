"""Two-stage reranking helper with explicit degraded fallback."""

from __future__ import annotations

from typing import Any, Callable

from rag_service.advanced_retrieval.cross_encoder import RerankError, rerank_documents


def two_stage_rerank(
    query: str,
    candidates: list[dict[str, Any]],
    *,
    top_k: int = 5,
    allow_degraded: bool = True,
    rerank_fn: Callable[..., tuple[list[dict[str, Any]], float]] | None = None,
) -> dict[str, Any]:
    """Run Stage-2 reranking over Stage-1 candidates; never fake rerank scores."""
    if not candidates:
        return {
            "results": [],
            "reranking_latency_ms": 0.0,
            "degraded": False,
            "degraded_reason": None,
        }

    fn = rerank_fn or rerank_documents
    try:
        reranked, latency_ms = fn(query, candidates, top_k=top_k)
        return {
            "results": reranked,
            "reranking_latency_ms": latency_ms,
            "degraded": False,
            "degraded_reason": None,
        }
    except (ValueError, RerankError, RuntimeError) as exc:
        if not allow_degraded:
            raise
        # Explicit degraded fallback: return original Stage-1 order untouched.
        fallback_items: list[dict[str, Any]] = []
        for rank, doc in enumerate(candidates[:top_k], start=1):
            fallback_items.append(
                {
                    **doc,
                    "original_rank": doc.get("final_rank") or doc.get("rank") or rank,
                    "original_score": doc.get("fusion_score", doc.get("score")),
                    "rerank_score": None,
                    "final_rank": rank,
                }
            )
        return {
            "results": fallback_items,
            "reranking_latency_ms": 0.0,
            "degraded": True,
            "degraded_reason": f"Reranking unavailable; returned Stage-1 hybrid order: {exc}",
        }
