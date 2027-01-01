"""Document retriever supporting top-K, relevance threshold, and category filters.

Key concepts for learning:
- Retrieval vs. generation:
  - Retrieval finds candidate documents relevant to the question.
  - Generation reads those candidates and writes a natural-language answer.
  - A bad RAG answer can be a **retrieval failure** (wrong/missing docs) OR a
    **generation failure** (model ignored or misread the retrieved docs).
- Top-K retrieval & relevance thresholds:
  - Top-K caps how many documents enter the prompt.
  - `score_threshold` drops weak matches so irrelevant text does not pollute
    the context window.
- Important warning:
  - Similarity scores are NOT calibrated probabilities or guarantees of true
    relevance—thresholds must be tuned empirically per embedding model.
"""

from __future__ import annotations

from typing import Any, Literal

from rag_service.semantic_search import semantic_search as numpy_semantic_search
from rag_service.vector_store import search as qdrant_search

RetrieverBackend = Literal["qdrant", "numpy"]


def retrieve_documents(
    query: str,
    top_k: int = 5,
    score_threshold: float | None = None,
    *,
    category: str | None = None,
    backend: RetrieverBackend = "qdrant",
) -> list[dict[str, Any]]:
    """Retrieve relevant documents with optional score threshold and category filter."""
    clean_query = query.strip()
    if not clean_query:
        raise ValueError("Search query cannot be empty.")
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    if backend == "qdrant":
        raw_results = qdrant_search(clean_query, top_k=top_k, category=category)
    elif backend == "numpy":
        # Fetch all when category filtering so post-filter still yields up to top_k.
        fetch_k = 30 if category else top_k
        candidates = numpy_semantic_search(clean_query, top_k=fetch_k, metric="cosine")
        if category:
            candidates = [c for c in candidates if c["category"] == category]
        raw_results = [
            {
                "document_id": c["id"],
                "title": c["title"],
                "category": c["category"],
                "content": c["content"],
                "score": c["score"],
                "rank": idx,
            }
            for idx, c in enumerate(candidates[:top_k], start=1)
        ]
    else:
        raise ValueError(f"Unsupported retriever backend: '{backend}'.")

    # Apply relevance threshold filter when provided.
    filtered: list[dict[str, Any]] = []
    for item in raw_results:
        score = float(item["score"])
        if score_threshold is not None and score < score_threshold:
            continue
        filtered.append(
            {
                "document_id": item.get("document_id", item.get("id", "")),
                "title": item.get("title", ""),
                "category": item.get("category", ""),
                "content": item.get("content", ""),
                "score": round(score, 6),
                "rank": len(filtered) + 1,
            }
        )
    return filtered
