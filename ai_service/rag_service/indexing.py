"""Document indexing pipeline and brute-force vs. Qdrant comparison.

Key concepts for learning:
- Indexing pipeline:
  1. Load & validate documents.
  2. Check embedding model compatibility so vectors from two different models
     are never mixed in the same collection.
  3. Reuse cached embeddings when content hash & model match.
  4. Construct Qdrant PointStruct records with deterministic UUID IDs.
  5. Batch upsert into Qdrant and persist collection metadata.
- Separating embedding time from retrieval time:
  - Embedding generation is a remote network API call (usually tens/hundreds of ms).
  - Vector retrieval is the local/server search step; measuring them separately
    gives an honest picture of where latency actually lives.
"""

from __future__ import annotations

import hashlib
import time
from typing import Any

import config
from rag_service.embeddings import embed_text
from rag_service.semantic_search import get_vector_store, load_documents
from rag_service.similarity import cosine_similarity
from rag_service.vector_store import (
    COLLECTION_NAME,
    _import_qdrant,
    batch_upsert_points,
    count_points,
    create_collection,
    doc_id_to_point_id,
    load_collection_meta,
    save_collection_meta,
    search_vectors,
)


def _doc_hash(doc: dict[str, Any]) -> str:
    text = f"{doc['title']}|{doc['category']}|{doc['content']}"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _validate_document(doc: dict[str, Any]) -> None:
    for field in ("id", "category", "title", "content"):
        val = doc.get(field)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Invalid document missing non-empty '{field}': {doc}")


def index_documents(
    *,
    collection_name: str = COLLECTION_NAME,
    force_reindex: bool = False,
) -> dict[str, Any]:
    """Validate, embed (reusing cache), and batch upsert all docs into Qdrant."""
    start = time.perf_counter()
    config.validate_embedding_config()

    documents = load_documents()
    for doc in documents:
        _validate_document(doc)

    model = config.NVIDIA_EMBEDDING_MODEL
    meta = load_collection_meta()
    existing_model = meta.get("model") if meta else None

    # Prevent mixing vectors produced by incompatible embedding models.
    if existing_model and existing_model != model and not force_reindex:
        raise RuntimeError(
            f"Collection '{collection_name}' was indexed with model '{existing_model}', "
            f"not '{model}'. Pass force_reindex=True to rebuild cleanly."
        )

    # Reuse the cached embeddings store from semantic_search.py.
    embedded_docs = get_vector_store(force_refresh=force_reindex)
    vector_size = len(embedded_docs[0]["embedding"])

    create_collection(
        collection_name=collection_name,
        vector_size=vector_size,
        recreate=force_reindex or (existing_model is not None and existing_model != model),
    )

    _, models = _import_qdrant()
    points: list[Any] = []
    content_hashes: dict[str, str] = {}
    for entry in embedded_docs:
        doc_id = entry["id"]
        h = _doc_hash(entry)
        content_hashes[doc_id] = h
        points.append(
            models.PointStruct(
                id=doc_id_to_point_id(doc_id),
                vector=entry["embedding"],
                payload={
                    "document_id": doc_id,
                    "title": entry["title"],
                    "category": entry["category"],
                    "content": entry["content"],
                    "content_hash": h,
                },
            )
        )

    upserted = batch_upsert_points(points, collection_name=collection_name)
    save_collection_meta(
        {
            "collection": collection_name,
            "model": model,
            "dimensions": vector_size,
            "content_hashes": content_hashes,
        }
    )

    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    return {
        "collection": collection_name,
        "embedding_model": model,
        "dimensions": vector_size,
        "indexed_count": upserted,
        "total_points": count_points(collection_name),
        "duration_ms": elapsed_ms,
    }


def compare_bruteforce_vs_qdrant(
    query: str,
    top_k: int = 5,
    category: str | None = None,
    *,
    collection_name: str = COLLECTION_NAME,
) -> dict[str, Any]:
    """Compare NumPy brute-force search and Qdrant local-mode search.

    Note: Embedding generation time is measured separately from retrieval time.
    Qdrant local mode performs brute-force scans (not server-side HNSW).
    """
    clean_query = query.strip()
    if not clean_query:
        raise ValueError("Search query cannot be empty.")

    # Step 1: Embed once so both searches are compared on the exact same vector.
    emb_start = time.perf_counter()
    query_vector = embed_text(clean_query, input_type="query")
    embedding_ms = round((time.perf_counter() - emb_start) * 1000, 3)

    # Step 2: NumPy brute-force retrieval time only.
    store = get_vector_store()
    bf_start = time.perf_counter()
    candidates = [
        d for d in store if category is None or d["category"] == category
    ]
    bf_scored = [
        (cosine_similarity(query_vector, d["embedding"]), d)
        for d in candidates
    ]
    bf_scored.sort(key=lambda item: item[0], reverse=True)
    bf_top = bf_scored[:top_k]
    bruteforce_ms = round((time.perf_counter() - bf_start) * 1000, 3)

    # Step 3: Qdrant retrieval time only.
    qd_start = time.perf_counter()
    qd_top = search_vectors(
        query_vector,
        top_k=top_k,
        category=category,
        collection_name=collection_name,
    )
    qdrant_ms = round((time.perf_counter() - qd_start) * 1000, 3)

    bf_ids = [d["id"] for _, d in bf_top]
    qd_ids = [r["document_id"] for r in qd_top]
    overlap_ids = [doc_id for doc_id in bf_ids if doc_id in set(qd_ids)]

    return {
        "query": clean_query,
        "top_k": top_k,
        "category": category,
        "embedding_ms": embedding_ms,
        "bruteforce_ms": bruteforce_ms,
        "qdrant_ms": qdrant_ms,
        "bruteforce_ids": bf_ids,
        "qdrant_ids": qd_ids,
        "bruteforce_scores": [round(s, 6) for s, _ in bf_top],
        "qdrant_scores": [r["score"] for r in qd_top],
        "overlap_count": len(overlap_ids),
        "overlap_ids": overlap_ids,
        "note": (
            "Qdrant local mode uses exact brute-force scan rather than server-side HNSW; "
            "use Qdrant server mode to benchmark true ANN/HNSW latency."
        ),
    }
