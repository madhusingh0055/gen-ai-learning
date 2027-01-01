"""Maximal Marginal Relevance (MMR) implemented from scratch using NumPy.

Key concepts for learning:
- Relevance vs. diversity:
  - Returning 5 near-identical chunks wastes context tokens and hides exceptions.
  - MMR balances query relevance against similarity to already-selected chunks:
        MMR(d) = lambda * sim(d, query) - (1 - lambda) * max_{s in S} sim(d, s)
- Lambda values:
  - lambda = 1.0  -> relevance only.
  - lambda = 0.75 -> relevance dominant.
  - lambda = 0.5  -> balanced relevance and diversity.
  - lambda = 0.25 -> diversity dominant.
  - lambda = 0.0  -> pure diversity after picking the single most relevant doc.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from rag_service.similarity import cosine_similarity


def maximal_marginal_relevance(
    query_embedding: Sequence[float],
    document_embeddings: Sequence[Sequence[float]],
    top_k: int = 5,
    lambda_mult: float = 0.5,
    *,
    relevance_scores: Sequence[float] | None = None,
) -> list[dict[str, Any]]:
    """Select diverse, relevant document indices using MMR.

    If `relevance_scores` are provided (e.g., normalized cross-encoder logits),
    they replace `cosine_similarity(query, doc)` in the relevance term while
    document embeddings still measure redundancy between candidates.
    """
    if not 0.0 <= lambda_mult <= 1.0:
        raise ValueError("lambda_mult must be between 0.0 and 1.0.")
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")
    n_docs = len(document_embeddings)
    if n_docs == 0:
        return []
    if relevance_scores is not None and len(relevance_scores) != n_docs:
        raise ValueError("relevance_scores length must match document_embeddings length.")

    # Precompute query relevance scores.
    if relevance_scores is not None:
        rel = [float(s) for s in relevance_scores]
    else:
        rel = [cosine_similarity(query_embedding, vec) for vec in document_embeddings]

    # Pick the single most relevant document first.
    first_idx = int(np.argmax(rel))
    selected: list[int] = [first_idx]
    selected_details: list[dict[str, Any]] = [
        {
            "index": first_idx,
            "relevance": round(rel[first_idx], 6),
            "redundancy": 0.0,
            "mmr_score": round(rel[first_idx], 6),
        }
    ]
    remaining = set(range(n_docs)) - {first_idx}

    limit = min(top_k, n_docs)
    while len(selected) < limit and remaining:
        best_idx = -1
        best_mmr = float("-inf")
        best_redundancy = 0.0

        for idx in sorted(remaining):
            max_sim = max(
                cosine_similarity(document_embeddings[idx], document_embeddings[s])
                for s in selected
            )
            mmr_score = lambda_mult * rel[idx] - (1.0 - lambda_mult) * max_sim
            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_idx = idx
                best_redundancy = max_sim

        selected.append(best_idx)
        remaining.remove(best_idx)
        selected_details.append(
            {
                "index": best_idx,
                "relevance": round(rel[best_idx], 6),
                "redundancy": round(best_redundancy, 6),
                "mmr_score": round(best_mmr, 6),
            }
        )

    return selected_details


def average_pairwise_similarity(embeddings: Sequence[Sequence[float]]) -> float:
    """Measure average cosine similarity across unique pairs (lower = more diverse)."""
    n = len(embeddings)
    if n < 2:
        return 0.0
    sims = [
        cosine_similarity(embeddings[i], embeddings[j])
        for i in range(n)
        for j in range(i + 1, n)
    ]
    return round(sum(sims) / len(sims), 6)
