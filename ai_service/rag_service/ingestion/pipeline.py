"""End-to-end document ingestion, chunking comparison, and reindexing pipeline."""

from __future__ import annotations

import hashlib
import re
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import config
from rag_service.embeddings import embed_documents, embed_text
from rag_service.generator import generate_answer
from rag_service.ingestion.chunkers import ChunkingStrategy, apply_chunking
from rag_service.ingestion.cleaner import clean_text
from rag_service.ingestion.loaders import SUPPORTED_EXTENSIONS, load_document
from rag_service.ingestion.metadata import build_chunk_record
from rag_service.vector_store import (
    _import_qdrant,
    batch_upsert_points,
    count_points,
    create_collection,
    doc_id_to_point_id,
    get_qdrant_client,
    search_vectors,
)

RAG_DIR = Path(__file__).resolve().parent.parent
KNOWLEDGE_DIR = RAG_DIR / "knowledge"
UPLOADS_DIR = RAG_DIR / "uploads"
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB limit

# Known knowledge document catalog mapping document_id -> filename.
DOCUMENT_REGISTRY: dict[str, str] = {
    "D001": "refund_policy.pdf",
    "D002": "subscription_policy.md",
    "D003": "troubleshooting.txt",
    "D004": "billing_policy.md",
    "D005": "account_policy.md",
    "D006": "product_features.md",
    "D007": "technical_codes.md",
}

_uploaded_registry: dict[str, Path] = {}


def collection_for_strategy(strategy: str, chunk_size: int = 500, chunk_overlap: int = 100) -> str:
    """Use a separate Qdrant collection per chunking experiment."""
    safe = re.sub(r"[^a-z0-9_]+", "_", strategy.lower())
    return f"clouddesk_chunks_{safe}_{chunk_size}_{chunk_overlap}"


def resolve_document_path(document_id: str) -> Path:
    """Resolve a document_id to a knowledge/ or uploads/ file path."""
    clean_id = document_id.strip()
    if clean_id in _uploaded_registry:
        return _uploaded_registry[clean_id]
    filename = DOCUMENT_REGISTRY.get(clean_id)
    if filename:
        return KNOWLEDGE_DIR / filename
    raise FileNotFoundError(
        f"Unknown document_id '{clean_id}'. Known IDs: {', '.join(sorted(DOCUMENT_REGISTRY))}."
    )


def save_uploaded_file(filename: str, content_bytes: bytes) -> dict[str, Any]:
    """Validate extension/size and store an uploaded document safely."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension '{ext}'. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
        )
    if len(content_bytes) == 0:
        raise ValueError("Uploaded file is empty.")
    if len(content_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError(f"File exceeds maximum allowed size ({MAX_UPLOAD_BYTES} bytes).")

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    document_id = f"U_{uuid.uuid4().hex[:8].upper()}"
    safe_name = f"{document_id}{ext}"
    dest = UPLOADS_DIR / safe_name
    dest.write_bytes(content_bytes)
    _uploaded_registry[document_id] = dest

    return {
        "document_id": document_id,
        "original_filename": filename,
        "stored_filename": safe_name,
        "file_type": ext.lstrip("."),
        "size_bytes": len(content_bytes),
    }


def chunk_document(
    document_id: str,
    *,
    strategy: ChunkingStrategy = "recursive",
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
) -> dict[str, Any]:
    """Load, clean, chunk, and attach metadata for a single document."""
    start = time.perf_counter()
    path = resolve_document_path(document_id)
    raw_records = load_document(path, document_id=document_id)

    chunks: list[dict[str, Any]] = []
    chunk_idx = 1
    full_clean_text_parts: list[str] = []

    for rec in raw_records:
        cleaned = clean_text(rec["content"])
        full_clean_text_parts.append(cleaned)
        raw_chunks = apply_chunking(
            cleaned,
            strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            embed_fn=embed_fn,
        )
        for item in raw_chunks:
            extra = (
                {"token_count_mode": item["token_count_mode"]}
                if "token_count_mode" in item
                else None
            )
            chunks.append(
                build_chunk_record(
                    document_id=rec["document_id"],
                    filename=rec["filename"],
                    page_number=rec["page_number"],
                    section=item["section"],
                    category=rec["metadata"].get("category", "general"),
                    chunk_index=chunk_idx,
                    content=item["content"],
                    chunking_strategy=strategy,
                    extra=extra,
                )
            )
            chunk_idx += 1

    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    sizes = [c["character_count"] for c in chunks]
    content_hash = hashlib.sha256("\n".join(full_clean_text_parts).encode("utf-8")).hexdigest()

    return {
        "document_id": document_id,
        "filename": path.name,
        "strategy": strategy,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "content_hash": content_hash,
        "chunk_count": len(chunks),
        "avg_chunk_size": round(sum(sizes) / len(sizes), 2) if sizes else 0.0,
        "min_chunk_size": min(sizes) if sizes else 0,
        "max_chunk_size": max(sizes) if sizes else 0,
        "total_characters": sum(sizes),
        "latency_ms": elapsed_ms,
        "chunks": chunks,
    }


def index_document_chunks(
    document_id: str,
    *,
    strategy: ChunkingStrategy = "recursive",
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    collection_name: str | None = None,
) -> dict[str, Any]:
    """Ingest a document into Qdrant, deleting obsolete chunks for that document_id."""
    config.validate_embedding_config()
    chunked = chunk_document(
        document_id,
        strategy=strategy,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = chunked["chunks"]
    if not chunks:
        raise ValueError(f"No chunks generated for document '{document_id}'.")

    target_collection = collection_name or collection_for_strategy(
        strategy, chunk_size, chunk_overlap
    )
    embeddings = embed_documents([c["content"] for c in chunks], input_type="passage")
    vector_size = len(embeddings[0])

    _, models = _import_qdrant()
    client = get_qdrant_client()
    create_collection(target_collection, vector_size=vector_size, recreate=False)

    # Delete obsolete chunks belonging to this document_id before upserting new ones
    # so reindexing a shortened/updated document never leaves stale chunks behind.
    client.delete(
        collection_name=target_collection,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(value=document_id),
                    )
                ]
            )
        ),
    )

    points = [
        models.PointStruct(
            id=doc_id_to_point_id(chunk["chunk_id"]),
            vector=vec,
            payload={**chunk, "content_hash": chunked["content_hash"]},
        )
        for chunk, vec in zip(chunks, embeddings)
    ]
    batch_upsert_points(points, collection_name=target_collection)

    return {
        "collection": target_collection,
        "document_id": document_id,
        "strategy": strategy,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "content_hash": chunked["content_hash"],
        "chunks_indexed": len(points),
        "total_points_in_collection": count_points(target_collection),
        "dimensions": vector_size,
    }


def compare_chunking_strategies(
    document_id: str,
    *,
    strategies: list[ChunkingStrategy] | None = None,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
) -> dict[str, Any]:
    """Compare chunk stats and sample chunks across strategies on one document."""
    chosen = strategies or ["fixed", "word", "sentence", "recursive", "markdown", "token"]
    comparisons: list[dict[str, Any]] = []
    for strat in chosen:
        res = chunk_document(
            document_id,
            strategy=strat,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            embed_fn=embed_fn,
        )
        comparisons.append(
            {
                "strategy": strat,
                "chunk_count": res["chunk_count"],
                "avg_chunk_size": res["avg_chunk_size"],
                "min_chunk_size": res["min_chunk_size"],
                "max_chunk_size": res["max_chunk_size"],
                "total_characters": res["total_characters"],
                "latency_ms": res["latency_ms"],
                "sample_chunks": [c["content"][:180] for c in res["chunks"][:2]],
            }
        )
    return {
        "document_id": document_id,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "comparisons": comparisons,
    }


def compare_rag_chunking(
    question: str,
    collections: list[str],
    *,
    top_k: int = 3,
) -> dict[str, Any]:
    """Run one question against multiple strategy collections and compare answers."""
    clean_q = question.strip()
    if not clean_q:
        raise ValueError("Question cannot be empty.")

    query_vector = embed_text(clean_q, input_type="query")
    results: list[dict[str, Any]] = []

    for coll in collections:
        hits = search_vectors(query_vector, top_k=top_k, collection_name=coll)
        context = "\n\n".join(
            f"[Source: {h['document_id']}]\nTitle: {h.get('title', '')}\nContent: {h['content']}"
            for h in hits
        )
        answer, meta = generate_answer(clean_q, context)
        results.append(
            {
                "collection": coll,
                "retrieved_chunks": hits,
                "answer": answer,
                "token_usage": meta["token_usage"],
                "generation_time_ms": meta["generation_time_ms"],
            }
        )

    return {"question": clean_q, "results": results}
