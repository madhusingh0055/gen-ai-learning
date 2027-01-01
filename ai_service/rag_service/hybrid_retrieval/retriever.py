"""HybridRetriever running BM25 and dense vector retrieval concurrently.

Key concepts for learning:
- Candidate generation vs. final top-K:
  - Each retriever first fetches `candidate_k` items (e.g., 20) so fusion has
    enough overlap before trimming to the final `top_k` (e.g., 5).
- Parallel retrieval:
  - Sparse BM25 and dense vector search are independent, so running them via
    `ThreadPoolExecutor(max_workers=2)` overlaps network/compute latency.
- Graceful degradation:
  - If one retriever fails (e.g., Qdrant unavailable or embedding API error),
    we fall back to the surviving retriever and mark `degraded=True` explicitly.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

from rag_service.embeddings import embed_documents, embed_text
from rag_service.hybrid_retrieval.fusion import weighted_fusion
from rag_service.hybrid_retrieval.rrf import reciprocal_rank_fusion, weighted_rrf
from rag_service.similarity import cosine_similarity
from rag_service.sparse_retrieval import retriever as sparse_ret

FusionMethod = Literal["sparse", "dense", "weighted", "rrf", "weighted_rrf"]
DenseBackend = Literal["qdrant", "numpy"]

# In-memory cache of dense chunk embeddings keyed by (model, corpus_hash) when
# using explicit dense_backend="numpy" over the exact same chunks as BM25.
_dense_chunk_cache: dict[str, list[float]] = {}
_dense_cache_key: tuple[str, str] | None = None


def _get_dense_chunk_vectors() -> dict[str, list[float]]:
    import config

    global _dense_chunk_cache, _dense_cache_key
    sparse_ret.ensure_sparse_indexes()
    config.validate_embedding_config()
    key = (config.NVIDIA_EMBEDDING_MODEL, sparse_ret._corpus_hash or "")
    if _dense_chunk_cache and _dense_cache_key == key:
        return _dense_chunk_cache

    chunk_ids = sorted(sparse_ret._chunk_map)
    texts = [
        f"{sparse_ret._chunk_map[cid]['section']}. {sparse_ret._chunk_map[cid]['content']}"
        for cid in chunk_ids
    ]
    vectors = embed_documents(texts, input_type="passage")
    _dense_chunk_cache = dict(zip(chunk_ids, vectors))
    _dense_cache_key = key
    return _dense_chunk_cache


def _dense_search_chunks(
    query: str,
    candidate_k: int,
    *,
    category: str | None = None,
    dense_backend: DenseBackend = "qdrant",
) -> list[dict[str, Any]]:
    sparse_ret.ensure_sparse_indexes()
    if dense_backend == "qdrant":
        from rag_service.vector_store import search as qdrant_search

        raw = qdrant_search(query, top_k=candidate_k, category=category)
        results: list[dict[str, Any]] = []
        for rank, item in enumerate(raw, start=1):
            cid = item.get("chunk_id") or item["document_id"]
            results.append(
                {
                    "chunk_id": cid,
                    "document_id": item["document_id"],
                    "category": item.get("category", ""),
                    "title": item.get("title", ""),
                    "content": item.get("content", ""),
                    "score": float(item["score"]),
                    "rank": rank,
                }
            )
        return results

    if dense_backend == "numpy":
        vectors = _get_dense_chunk_vectors()
        q_vec = embed_text(query, input_type="query")
        scored: list[tuple[float, str]] = []
        for cid, vec in vectors.items():
            ch = sparse_ret._chunk_map[cid]
            if category and ch["category"] != category:
                continue
            scored.append((cosine_similarity(q_vec, vec), cid))
        scored.sort(key=lambda x: (-x[0], x[1]))
        results = []
        for rank, (score, cid) in enumerate(scored[:candidate_k], start=1):
            ch = sparse_ret._chunk_map[cid]
            results.append(
                {
                    "chunk_id": cid,
                    "document_id": ch["document_id"],
                    "category": ch["category"],
                    "title": ch["section"],
                    "content": ch["content"],
                    "score": round(score, 6),
                    "rank": rank,
                }
            )
        return results

    raise ValueError(f"Unsupported dense_backend: '{dense_backend}'.")


def _sparse_search_chunks(
    query: str,
    candidate_k: int,
    *,
    category: str | None = None,
) -> list[dict[str, Any]]:
    fetch_k = candidate_k * 3 if category else candidate_k
    raw = sparse_ret.search_bm25(query, top_k=fetch_k)
    if category:
        raw = [r for r in raw if r["category"] == category]
    return raw[:candidate_k]


class HybridRetriever:
    """Combines BM25 sparse retrieval and dense vector retrieval."""

    def search(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 20,
        fusion_method: FusionMethod = "rrf",
        alpha: float = 0.5,
        rrf_k: int = 60,
        *,
        bm25_weight: float = 1.0,
        dense_weight: float = 1.0,
        normalization: str = "min_max",
        category: str | None = None,
        dense_backend: DenseBackend = "qdrant",
        allow_degraded: bool = True,
        debug: bool = False,
    ) -> dict[str, Any]:
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("Search query cannot be empty.")
        if top_k < 1 or candidate_k < 1:
            raise ValueError("top_k and candidate_k must be at least 1.")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0.0 and 1.0.")
        if rrf_k < 0:
            raise ValueError("rrf_k must be >= 0.")
        if fusion_method not in {"sparse", "dense", "weighted", "rrf", "weighted_rrf"}:
            raise ValueError(f"Unsupported fusion_method: '{fusion_method}'.")

        total_start = time.perf_counter()
        sparse_results: list[dict[str, Any]] = []
        dense_results: list[dict[str, Any]] = []
        errors: list[str] = []

        # Run needed retrievers concurrently via ThreadPoolExecutor.
        need_sparse = fusion_method != "dense"
        need_dense = fusion_method != "sparse"

        with ThreadPoolExecutor(max_workers=2) as pool:
            sparse_future = (
                pool.submit(_sparse_search_chunks, clean_query, candidate_k, category=category)
                if need_sparse
                else None
            )
            dense_future = (
                pool.submit(
                    _dense_search_chunks,
                    clean_query,
                    candidate_k,
                    category=category,
                    dense_backend=dense_backend,
                )
                if need_dense
                else None
            )

            if sparse_future is not None:
                try:
                    sparse_results = sparse_future.result()
                except Exception as exc:
                    errors.append(f"sparse: {exc}")

            if dense_future is not None:
                try:
                    dense_results = dense_future.result()
                except Exception as exc:
                    errors.append(f"dense: {exc}")

        degraded = bool(errors)
        if degraded and not allow_degraded:
            raise RuntimeError("; ".join(errors))
        if not sparse_results and not dense_results and errors:
            raise RuntimeError("Both retrievers failed: " + "; ".join(errors))

        # Apply selected fusion method.
        if fusion_method == "sparse":
            fused = weighted_fusion(sparse_results, [], alpha=0.0, normalization=normalization)
        elif fusion_method == "dense":
            fused = weighted_fusion([], dense_results, alpha=1.0, normalization=normalization)
        elif fusion_method == "weighted":
            if degraded and not dense_results:
                fused = weighted_fusion(sparse_results, [], alpha=0.0, normalization=normalization)
            elif degraded and not sparse_results:
                fused = weighted_fusion([], dense_results, alpha=1.0, normalization=normalization)
            else:
                fused = weighted_fusion(
                    sparse_results, dense_results, alpha=alpha, normalization=normalization
                )
        elif fusion_method == "rrf":
            lists = [lst for lst in (sparse_results, dense_results) if lst]
            # Preserve slot alignment for bm25_rank / dense_rank even if one is empty.
            fused = reciprocal_rank_fusion([sparse_results, dense_results], k=rrf_k) if lists else []
        else:  # weighted_rrf
            fused = weighted_rrf(
                [sparse_results, dense_results],
                weights=[bm25_weight, dense_weight],
                k=rrf_k,
            )

        elapsed_ms = round((time.perf_counter() - total_start) * 1000, 3)
        trimmed = fused[:top_k]

        payload: dict[str, Any] = {
            "query": clean_query,
            "fusion_method": fusion_method,
            "degraded": degraded,
            "degraded_reason": "; ".join(errors) if errors else None,
            "latency_ms": elapsed_ms,
            "results": [
                {
                    "chunk_id": item["chunk_id"],
                    "document_id": item["document_id"],
                    "category": item.get("category", ""),
                    "content": item["content"],
                    "bm25_rank": item.get("bm25_rank"),
                    "dense_rank": item.get("dense_rank"),
                    "bm25_score": item.get("bm25_score"),
                    "dense_score": item.get("dense_score"),
                    "fusion_score": item["fusion_score"],
                    "final_rank": item["final_rank"],
                }
                for item in trimmed
            ],
        }
        if debug:
            payload.update(
                {
                    "sparse_candidates": sparse_results,
                    "dense_candidates": dense_results,
                    "deduplicated_count": len(fused),
                    "alpha": alpha,
                    "rrf_k": rrf_k,
                    "normalization": normalization,
                    "fusion_details": fused,
                }
            )
        return payload


def compare_fusion_methods(
    query: str,
    top_k: int = 5,
    candidate_k: int = 20,
    *,
    alpha: float = 0.5,
    rrf_k: int = 60,
    category: str | None = None,
    dense_backend: DenseBackend = "qdrant",
) -> dict[str, Any]:
    """Compare BM25, dense, weighted fusion, RRF, and weighted RRF."""
    retriever = HybridRetriever()
    methods: dict[str, dict[str, Any]] = {
        "bm25": retriever.search(query, top_k=top_k, candidate_k=candidate_k, fusion_method="sparse", category=category, dense_backend=dense_backend),
        "dense": retriever.search(query, top_k=top_k, candidate_k=candidate_k, fusion_method="dense", category=category, dense_backend=dense_backend),
        "weighted": retriever.search(query, top_k=top_k, candidate_k=candidate_k, fusion_method="weighted", alpha=alpha, category=category, dense_backend=dense_backend),
        "rrf": retriever.search(query, top_k=top_k, candidate_k=candidate_k, fusion_method="rrf", rrf_k=rrf_k, category=category, dense_backend=dense_backend),
        "weighted_rrf": retriever.search(query, top_k=top_k, candidate_k=candidate_k, fusion_method="weighted_rrf", rrf_k=rrf_k, bm25_weight=1.5, dense_weight=1.0, category=category, dense_backend=dense_backend),
    }
    return {"query": query.strip(), "methods": methods}
