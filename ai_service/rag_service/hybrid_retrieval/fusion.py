"""Weighted score fusion combining normalized sparse and dense scores.

Formula:
    final_score = alpha * dense_norm + (1 - alpha) * sparse_norm

Key details:
- alpha = 0.0  -> pure sparse (BM25) ranking.
- alpha = 0.25 -> sparse-dominant.
- alpha = 0.5  -> balanced.
- alpha = 0.75 -> dense-dominant.
- alpha = 1.0  -> pure dense ranking.
- Absent document policy (for min-max fusion): receives 0.0 contribution from
  the retriever that did not return it.
- Deduplication: each retriever list is deduplicated by `chunk_id` keeping its
  highest score.
"""

from __future__ import annotations

from typing import Any

from rag_service.hybrid_retrieval.normalization import normalize_scores


def _dedupe_by_best_score(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    best: dict[str, dict[str, Any]] = {}
    for item in results:
        cid = item["chunk_id"]
        score = float(item["score"])
        if cid not in best or score > float(best[cid]["score"]):
            best[cid] = item
    return sorted(best.values(), key=lambda x: (-float(x["score"]), x["chunk_id"]))


def _normalize_map(
    results: list[dict[str, Any]],
    method: str,
) -> dict[str, float]:
    if not results:
        return {}
    raw_scores = [float(r["score"]) for r in results]
    norm_scores = normalize_scores(raw_scores, method=method)
    return {r["chunk_id"]: norm for r, norm in zip(results, norm_scores)}


def weighted_fusion(
    sparse_results: list[dict[str, Any]],
    dense_results: list[dict[str, Any]],
    alpha: float = 0.5,
    *,
    normalization: str = "min_max",
) -> list[dict[str, Any]]:
    """Fuse sparse and dense results using normalized weighted score addition."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0.0 and 1.0.")

    sparse_deduped = _dedupe_by_best_score(sparse_results)
    dense_deduped = _dedupe_by_best_score(dense_results)

    sparse_norm = _normalize_map(sparse_deduped, normalization)
    dense_norm = _normalize_map(dense_deduped, normalization)

    sparse_rank_map = {r["chunk_id"]: idx for idx, r in enumerate(sparse_deduped, start=1)}
    dense_rank_map = {r["chunk_id"]: idx for idx, r in enumerate(dense_deduped, start=1)}
    sparse_raw_map = {r["chunk_id"]: float(r["score"]) for r in sparse_deduped}
    dense_raw_map = {r["chunk_id"]: float(r["score"]) for r in dense_deduped}
    meta_map: dict[str, dict[str, Any]] = {}
    for item in sparse_deduped + dense_deduped:
        meta_map.setdefault(item["chunk_id"], item)

    # Endpoint modes strictly return only candidates from the active retriever
    # so alpha=0 reproduces sparse ranking and alpha=1 reproduces dense ranking.
    if alpha == 0.0:
        all_ids = [r["chunk_id"] for r in sparse_deduped]
    elif alpha == 1.0:
        all_ids = [r["chunk_id"] for r in dense_deduped]
    else:
        all_ids = sorted(set(sparse_raw_map) | set(dense_raw_map))

    fused: list[dict[str, Any]] = []
    for cid in all_ids:
        s_n = sparse_norm.get(cid, 0.0)
        d_n = dense_norm.get(cid, 0.0)
        score = alpha * d_n + (1.0 - alpha) * s_n
        base = meta_map[cid]
        fused.append(
            {
                **base,
                "bm25_rank": sparse_rank_map.get(cid),
                "dense_rank": dense_rank_map.get(cid),
                "bm25_score": round(sparse_raw_map[cid], 6) if cid in sparse_raw_map else None,
                "dense_score": round(dense_raw_map[cid], 6) if cid in dense_raw_map else None,
                "bm25_norm": round(s_n, 6),
                "dense_norm": round(d_n, 6),
                "fusion_score": round(score, 6),
            }
        )

    # Deterministic tie-breaking by chunk_id ascending.
    fused.sort(key=lambda x: (-x["fusion_score"], x["chunk_id"]))
    for rank, item in enumerate(fused, start=1):
        item["final_rank"] = rank
    return fused
