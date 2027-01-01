"""Reciprocal Rank Fusion (RRF) and Weighted RRF implemented from scratch.

Key concepts for learning:
- Formula:
    RRF(d) = sum over lists i of  1 / (k + rank_i(d))
    Weighted RRF(d) = sum over lists i of  weight_i / (k + rank_i(d))
- Why RRF needs NO score normalization:
  - It uses **1-based ordinal ranks** (1st, 2nd, 3rd...) instead of raw scores,
    so BM25's unbounded scale and cosine similarity's [-1, 1] scale combine
    cleanly without outlier distortion.
- Missing documents receive 0 contribution from lists where they do not appear.
- Parameter `k` (commonly 60):
  - Small `k` (e.g. 10) rewards top-1 hits much more steeply.
  - Larger `k` (e.g. 60-100) flattens rank gaps and rewards consensus across lists.
- Weighted RRF:
  - Useful when one retriever is systematically stronger for your domain (e.g.,
    giving BM25 higher weight on log/error-code search).
"""

from __future__ import annotations

from typing import Any


def _dedupe_ranked_list(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Preserve first (highest-ranked) occurrence of each chunk_id."""
    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for item in results:
        cid = item["chunk_id"]
        if cid not in seen:
            seen.add(cid)
            deduped.append(item)
    return deduped


def weighted_rrf(
    ranked_results: list[list[dict[str, Any]]],
    weights: list[float],
    k: int = 60,
) -> list[dict[str, Any]]:
    """Combine multiple ranked lists using Weighted Reciprocal Rank Fusion."""
    if k < 0:
        raise ValueError("RRF parameter k must be >= 0.")
    if len(ranked_results) != len(weights):
        raise ValueError("ranked_results and weights must have the same length.")
    if any(w < 0 for w in weights):
        raise ValueError("RRF weights must be non-negative.")
    if weights and sum(weights) == 0:
        raise ValueError("At least one RRF weight must be positive.")

    scores: dict[str, float] = {}
    meta_map: dict[str, dict[str, Any]] = {}
    per_list_ranks: list[dict[str, int]] = []
    per_list_scores: list[dict[str, float]] = []

    for results, weight in zip(ranked_results, weights):
        deduped = _dedupe_ranked_list(results)
        r_map: dict[str, int] = {}
        s_map: dict[str, float] = {}
        for rank, item in enumerate(deduped, start=1):
            cid = item["chunk_id"]
            r_map[cid] = rank
            s_map[cid] = float(item["score"])
            meta_map.setdefault(cid, item)
            scores[cid] = scores.get(cid, 0.0) + (weight / (k + rank))
        per_list_ranks.append(r_map)
        per_list_scores.append(s_map)

    fused: list[dict[str, Any]] = []
    for cid, rrf_score in scores.items():
        base = meta_map[cid]
        entry: dict[str, Any] = {
            **base,
            "bm25_rank": per_list_ranks[0].get(cid) if len(per_list_ranks) > 0 else None,
            "dense_rank": per_list_ranks[1].get(cid) if len(per_list_ranks) > 1 else None,
            "bm25_score": round(per_list_scores[0][cid], 6) if len(per_list_scores) > 0 and cid in per_list_scores[0] else None,
            "dense_score": round(per_list_scores[1][cid], 6) if len(per_list_scores) > 1 and cid in per_list_scores[1] else None,
            "fusion_score": round(rrf_score, 6),
        }
        fused.append(entry)

    # Deterministic tie-breaking by chunk_id ascending.
    fused.sort(key=lambda x: (-x["fusion_score"], x["chunk_id"]))
    for rank, item in enumerate(fused, start=1):
        item["final_rank"] = rank
    return fused


def reciprocal_rank_fusion(
    ranked_results: list[list[dict[str, Any]]],
    k: int = 60,
) -> list[dict[str, Any]]:
    """Standard equal-weight Reciprocal Rank Fusion (RRF)."""
    weights = [1.0] * len(ranked_results)
    return weighted_rrf(ranked_results, weights=weights, k=k)
