"""Exact, chunk-ID, and near-duplicate document deduplication.

Key concepts for learning:
- Exact dedupe (SHA-256 hash) removes byte-identical text.
- Chunk-ID dedupe guarantees each chunk appears at most once.
- Near-duplicate dedupe uses embedding cosine similarity with a **high**
  default threshold (e.g. 0.96) so overlapping chunk repeats are removed
  without accidentally dropping distinct policy exceptions with similar wording.
"""

from __future__ import annotations

import hashlib
from typing import Any

from rag_service.similarity import cosine_similarity


def _content_hash(text: str) -> str:
    normalized = " ".join(text.strip().lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def deduplicate_documents(
    documents: list[dict[str, Any]],
    *,
    embeddings: dict[str, list[float]] | None = None,
    similarity_threshold: float = 0.96,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Remove duplicate chunk IDs, exact duplicates, and near-duplicates."""
    if not 0.0 <= similarity_threshold <= 1.0:
        raise ValueError("similarity_threshold must be between 0.0 and 1.0.")

    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    kept: list[dict[str, Any]] = []
    kept_vectors: list[list[float]] = []

    stats = {
        "input_count": len(documents),
        "dropped_chunk_id": 0,
        "dropped_exact": 0,
        "dropped_near_duplicate": 0,
    }

    for doc in documents:
        cid = doc.get("chunk_id") or doc.get("document_id", "")
        if cid in seen_ids:
            stats["dropped_chunk_id"] += 1
            continue

        h = _content_hash(doc.get("content", ""))
        if h in seen_hashes:
            stats["dropped_exact"] += 1
            continue

        vec = embeddings.get(cid) if embeddings else None
        if vec is not None and kept_vectors:
            max_sim = max(cosine_similarity(vec, kv) for kv in kept_vectors)
            if max_sim >= similarity_threshold:
                stats["dropped_near_duplicate"] += 1
                continue

        seen_ids.add(cid)
        seen_hashes.add(h)
        kept.append(doc)
        if vec is not None:
            kept_vectors.append(vec)

    stats["kept_count"] = len(kept)
    return kept, stats
