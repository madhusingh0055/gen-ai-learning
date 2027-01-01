"""In-memory vector store, local JSON embedding cache, semantic & keyword search.

Key concepts for learning:
- Top-K retrieval:
  - Scores every document against the query and returns only the K most
    relevant matches (e.g., top_k=3 or 5).
- Brute-force vector search:
  - Compares the query vector directly against all N document vectors.
  - Time complexity:  O(N * d) per query (fast for hundreds/thousands of docs).
  - Space complexity: O(N * d) to hold all embeddings in memory.
  - For millions of documents, vector databases use ANN indexes (e.g., HNSW).
- Keyword vs. semantic search:
  - Keyword search counts exact overlapping words (fails on paraphrases like
    "money deducted two times" vs. "duplicate payment policy").
  - Semantic search compares vector similarity so paraphrases can still match.
- Limitations of embedding-based retrieval:
  - Can struggle with negation ("not charged" vs. "charged"), exact IDs/codes,
    very short/ambiguous queries, and domain jargon absent from pre-training.
- Cache invalidation:
  - Cached embeddings are automatically regenerated whenever `documents.json`
    content OR `NVIDIA_EMBEDDING_MODEL` changes.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Literal

import config
from rag_service.embeddings import embed_documents, embed_text
from rag_service.similarity import (
    cosine_similarity,
    dot_product,
    euclidean_distance,
)

MetricName = Literal["cosine", "dot", "euclidean"]

RAG_DIR = Path(__file__).resolve().parent
DOCUMENTS_PATH = RAG_DIR / "documents.json"
CACHE_PATH = RAG_DIR / ".embeddings_cache.json"

# Simple in-memory vector store holding docs + metadata + embeddings.
_vector_store: list[dict[str, Any]] = []
_store_key: tuple[str, str] | None = None


def load_documents() -> list[dict[str, Any]]:
    """Load fictional CloudDesk support documents from documents.json."""
    return json.loads(DOCUMENTS_PATH.read_text(encoding="utf-8"))


def _compute_documents_hash(documents: list[dict[str, Any]]) -> str:
    canonical = json.dumps(documents, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _load_cache() -> dict[str, Any] | None:
    if not CACHE_PATH.exists():
        return None
    try:
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def _save_cache(model: str, docs_hash: str, embeddings: list[list[float]]) -> None:
    payload = {
        "model": model,
        "documents_hash": docs_hash,
        "embeddings": embeddings,
    }
    CACHE_PATH.write_text(json.dumps(payload), encoding="utf-8")


def get_vector_store(*, force_refresh: bool = False) -> list[dict[str, Any]]:
    """Build or load the in-memory vector store with automatic cache invalidation."""
    global _vector_store, _store_key

    config.validate_embedding_config()
    documents = load_documents()
    docs_hash = _compute_documents_hash(documents)
    model = config.NVIDIA_EMBEDDING_MODEL
    current_key = (model, docs_hash)

    if not force_refresh and _vector_store and _store_key == current_key:
        return _vector_store

    cached = None if force_refresh else _load_cache()
    if (
        cached is not None
        and cached.get("model") == model
        and cached.get("documents_hash") == docs_hash
        and isinstance(cached.get("embeddings"), list)
        and len(cached["embeddings"]) == len(documents)
    ):
        embeddings = cached["embeddings"]
        print(f"[VectorStore] Loaded {len(embeddings)} cached embeddings for model={model}.")
    else:
        print(f"[VectorStore] Cache miss/invalidated; embedding {len(documents)} documents...")
        texts = [f"{doc['title']}. {doc['content']}" for doc in documents]
        embeddings = embed_documents(texts, input_type="passage")
        _save_cache(model, docs_hash, embeddings)

    _vector_store = [
        {**doc, "embedding": vector}
        for doc, vector in zip(documents, embeddings)
    ]
    _store_key = current_key
    return _vector_store


def _score_vector(
    query_vec: list[float],
    doc_vec: list[float],
    metric: MetricName,
) -> float:
    if metric == "cosine":
        return cosine_similarity(query_vec, doc_vec)
    if metric == "dot":
        return dot_product(query_vec, doc_vec)
    if metric == "euclidean":
        return euclidean_distance(query_vec, doc_vec)
    raise ValueError(f"Unsupported metric: '{metric}'. Use cosine, dot, or euclidean.")


def semantic_search(
    query: str,
    top_k: int = 5,
    metric: MetricName = "cosine",
) -> list[dict[str, Any]]:
    """Embed query, compare against all document vectors, and return top K matches."""
    clean_query = query.strip()
    if not clean_query:
        raise ValueError("Search query cannot be empty.")
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    store = get_vector_store()
    query_embedding = embed_text(clean_query, input_type="query")

    scored: list[tuple[float, dict[str, Any]]] = []
    for entry in store:
        score = _score_vector(query_embedding, entry["embedding"], metric)
        scored.append((score, entry))

    # Euclidean distance: smaller = closer (ascending).
    # Cosine similarity / dot product: larger = more similar (descending).
    reverse = metric != "euclidean"
    scored.sort(key=lambda item: item[0], reverse=reverse)

    results: list[dict[str, Any]] = []
    for rank, (score, entry) in enumerate(scored[:top_k], start=1):
        results.append(
            {
                "rank": rank,
                "id": entry["id"],
                "category": entry["category"],
                "title": entry["title"],
                "content": entry["content"],
                "score": round(score, 6),
                "metric": metric,
            }
        )
    return results


_STOP_WORDS = {
    "a", "an", "and", "are", "for", "how", "i", "in", "is", "me",
    "my", "of", "on", "the", "to", "was", "what", "with", "you",
}


def _tokenize_words(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    filtered = {w for w in words if w not in _STOP_WORDS}
    return filtered or set(words)


def keyword_search(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Simple word-overlap keyword search for comparison with semantic search."""
    clean_query = query.strip()
    if not clean_query:
        raise ValueError("Search query cannot be empty.")
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    query_words = _tokenize_words(clean_query)
    documents = load_documents()

    scored: list[tuple[int, float, dict[str, Any]]] = []
    for doc in documents:
        doc_words = _tokenize_words(f"{doc['title']} {doc['content']}")
        overlap = len(query_words & doc_words)
        ratio = overlap / len(query_words) if query_words else 0.0
        scored.append((overlap, ratio, doc))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)

    results: list[dict[str, Any]] = []
    for rank, (overlap, ratio, doc) in enumerate(scored[:top_k], start=1):
        results.append(
            {
                "rank": rank,
                "id": doc["id"],
                "category": doc["category"],
                "title": doc["title"],
                "content": doc["content"],
                "overlap_count": overlap,
                "score": round(ratio, 4),
            }
        )
    return results


def compare_search(
    query: str,
    top_k: int = 5,
    metric: MetricName = "cosine",
) -> dict[str, Any]:
    """Return both keyword and semantic search results for the same query."""
    return {
        "query": query.strip(),
        "metric": metric,
        "top_k": top_k,
        "keyword_results": keyword_search(query, top_k=top_k),
        "semantic_results": semantic_search(query, top_k=top_k, metric=metric),
    }
