"""Parent-Child Retrieval architecture.

Key concepts for learning:
- Why Parent-Child Retrieval?
  - Small child chunks (e.g. 400 chars) produce focused embeddings that accurately
    match specific user questions.
  - Large parent chunks (e.g. 2000 chars) contain surrounding policy conditions,
    exceptions, and context so the LLM answers accurately instead of guessing.
- Decoupled storage:
  - Child vectors live in Qdrant (or isolated NumPy namespace).
  - Parent full text and child->parent mappings live in `JsonDocumentStore`.
- Deduplication:
  - If two retrieved child chunks belong to the same parent, that parent is
    returned ONCE while keeping both child chunks and their relevance scores.
"""

from __future__ import annotations

import time
from typing import Any, Callable

from rag_service.advanced_indexing.document_store import (
    MAX_PARENT_CONTEXT_CHARS,
    JsonDocumentStore,
    cached_embed_documents,
    cached_embed_query,
    clip_context,
    compute_context_stats,
    count_namespace_vectors,
    deterministic_point_id,
    load_knowledge_corpus,
    safe_collection_name,
    search_namespace_vectors,
    split_into_sections,
    upsert_namespace_vectors,
)
from rag_service.ingestion.chunkers import fixed_size_chunking

COLLECTION_NAME = safe_collection_name("parent_child")
STORE_NAME = "parent_child"


def build_parent_child_chunks(
    doc: dict[str, Any],
    *,
    parent_chunk_size: int = 2000,
    child_chunk_size: int = 400,
    child_chunk_overlap: int = 50,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split a document into parent chunks and smaller overlapping child chunks."""
    if child_chunk_size >= parent_chunk_size:
        raise ValueError("child_chunk_size must be smaller than parent_chunk_size.")

    parents: list[dict[str, Any]] = []
    children: list[dict[str, Any]] = []
    parent_idx = 0

    for sec in split_into_sections(doc):
        parent_texts = fixed_size_chunking(
            sec["content"],
            chunk_size=parent_chunk_size,
            chunk_overlap=0,
        )
        for p_text in parent_texts:
            parent_idx += 1
            parent_id = f"{doc['document_id']}-P{parent_idx:03d}"
            child_texts = fixed_size_chunking(
                p_text,
                chunk_size=child_chunk_size,
                chunk_overlap=child_chunk_overlap,
            )
            child_ids: list[str] = []
            for c_idx, c_text in enumerate(child_texts, start=1):
                chunk_id = f"{parent_id}-C{c_idx:03d}"
                child_ids.append(chunk_id)
                children.append(
                    {
                        "chunk_id": chunk_id,
                        "parent_id": parent_id,
                        "document_id": doc["document_id"],
                        "filename": doc["filename"],
                        "category": doc["category"],
                        "section": sec["section"],
                        "page_number": sec["page_number"],
                        "content": c_text,
                    }
                )
            parents.append(
                {
                    "parent_id": parent_id,
                    "document_id": doc["document_id"],
                    "filename": doc["filename"],
                    "category": doc["category"],
                    "section": sec["section"],
                    "page_number": sec["page_number"],
                    "content": p_text,
                    "child_ids": child_ids,
                    "character_count": len(p_text),
                }
            )
    return parents, children


def index_parent_child(
    *,
    parent_chunk_size: int = 2000,
    child_chunk_size: int = 400,
    child_chunk_overlap: int = 50,
    force_reindex: bool = False,
    backend: str = "qdrant",
    document_ids: list[str] | None = None,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
) -> dict[str, Any]:
    """Index child chunk vectors and store parent content + relationships in JSON."""
    start = time.perf_counter()
    store = JsonDocumentStore(STORE_NAME)
    data = store.load()
    corpus = load_knowledge_corpus(document_ids)
    current_doc_ids = {d["document_id"] for d in corpus}

    doc_versions: dict[str, str] = data["doc_versions"]
    records: dict[str, dict[str, Any]] = data["records"]  # parent_id -> parent
    rels: dict[str, str] = data["relationships"]  # chunk_id -> parent_id

    # Remove obsolete docs deleted from corpus when doing full indexing
    removed_docs: set[str] = set()
    if document_ids is None:
        removed_docs = set(doc_versions.keys()) - current_doc_ids

    changed_docs: list[dict[str, Any]] = []
    skipped_docs = 0
    config_tag = f"{parent_chunk_size}:{child_chunk_size}:{child_chunk_overlap}"
    for doc in corpus:
        version_key = f"{doc['content_hash']}:{config_tag}"
        if not force_reindex and doc_versions.get(doc["document_id"]) == version_key:
            skipped_docs += 1
        else:
            changed_docs.append(doc)

    remove_ids = removed_docs | {d["document_id"] for d in changed_docs}
    if remove_ids:
        records = {pid: p for pid, p in records.items() if p["document_id"] not in remove_ids}
        rels = {cid: pid for cid, pid in rels.items() if pid in records}
        for rid in removed_docs:
            doc_versions.pop(rid, None)

    new_children: list[dict[str, Any]] = []
    for doc in changed_docs:
        parents, children = build_parent_child_chunks(
            doc,
            parent_chunk_size=parent_chunk_size,
            child_chunk_size=child_chunk_size,
            child_chunk_overlap=child_chunk_overlap,
        )
        for p in parents:
            records[p["parent_id"]] = p
        for c in children:
            rels[c["chunk_id"]] = c["parent_id"]
        new_children.extend(children)
        doc_versions[doc["document_id"]] = f"{doc['content_hash']}:{config_tag}"

    embed_stats = {"cache_hits": 0, "api_embedded": 0, "api_calls": 0}
    points: list[dict[str, Any]] = []
    if new_children:
        vectors, embed_stats = cached_embed_documents(
            [c["content"] for c in new_children],
            embed_fn=embed_fn,
        )
        for child, vec in zip(new_children, vectors):
            points.append(
                {
                    "id": deterministic_point_id(COLLECTION_NAME, child["chunk_id"]),
                    "vector": vec,
                    "payload": child,
                }
            )

    total_vectors = upsert_namespace_vectors(
        COLLECTION_NAME,
        points,
        backend=backend,
        remove_document_ids=remove_ids or None,
    )
    data["doc_versions"] = doc_versions
    data["records"] = records
    data["relationships"] = rels
    store.save(data)

    return {
        "strategy": "parent_child",
        "collection": COLLECTION_NAME,
        "backend": backend,
        "parent_chunk_size": parent_chunk_size,
        "child_chunk_size": child_chunk_size,
        "child_chunk_overlap": child_chunk_overlap,
        "indexed_documents": len(changed_docs),
        "skipped_documents": skipped_docs,
        "removed_documents": len(removed_docs),
        "parents_count": len(records),
        "children_indexed": len(new_children),
        "stored_vectors": total_vectors,
        "embedding_stats": embed_stats,
        "indexing_latency_ms": round((time.perf_counter() - start) * 1000, 2),
    }


def parent_child_search(
    query: str,
    top_k: int = 5,
    *,
    child_candidate_multiplier: int = 3,
    max_parent_chars: int = MAX_PARENT_CONTEXT_CHARS,
    backend: str = "qdrant",
    embed_query_fn: Callable[[str], list[float]] | None = None,
) -> dict[str, Any]:
    """Retrieve relevant child chunks, resolve parent IDs, and deduplicate parents."""
    start = time.perf_counter()
    clean_query = query.strip()
    if not clean_query:
        raise ValueError("Query cannot be empty.")

    store = JsonDocumentStore(STORE_NAME)
    data = store.load()
    parents_map: dict[str, dict[str, Any]] = data["records"]
    qvec = cached_embed_query(clean_query, embed_query_fn=embed_query_fn)

    candidate_k = max(top_k, top_k * child_candidate_multiplier)
    child_hits = search_namespace_vectors(
        COLLECTION_NAME,
        qvec,
        top_k=candidate_k,
        backend=backend,
    )

    retrieved_children: list[dict[str, Any]] = []
    parent_buckets: dict[str, dict[str, Any]] = {}
    for hit in child_hits:
        payload = hit["payload"]
        parent_id = payload.get("parent_id")
        child_entry = {
            "chunk_id": payload.get("chunk_id"),
            "parent_id": parent_id,
            "document_id": payload.get("document_id"),
            "section": payload.get("section"),
            "page_number": payload.get("page_number"),
            "content": payload.get("content", ""),
            "score": hit["score"],
            "child_rank": hit["rank"],
        }
        retrieved_children.append(child_entry)
        if not parent_id or parent_id not in parents_map:
            continue
        if parent_id not in parent_buckets:
            parent_doc = parents_map[parent_id]
            clipped, truncated = clip_context(parent_doc["content"], max_parent_chars)
            parent_buckets[parent_id] = {
                "parent_id": parent_id,
                "document_id": parent_doc["document_id"],
                "filename": parent_doc["filename"],
                "category": parent_doc["category"],
                "section": parent_doc["section"],
                "page_number": parent_doc["page_number"],
                "content": clipped,
                "truncated": truncated,
                "score": hit["score"],
                "matched_children": [child_entry],
            }
        else:
            parent_buckets[parent_id]["matched_children"].append(child_entry)
            if hit["score"] > parent_buckets[parent_id]["score"]:
                parent_buckets[parent_id]["score"] = hit["score"]

    results = sorted(
        parent_buckets.values(),
        key=lambda item: (-item["score"], item["parent_id"]),
    )[:top_k]
    for rank, item in enumerate(results, start=1):
        item["rank"] = rank

    passages = [r["content"] for r in results]
    stats = compute_context_stats(passages)
    return {
        "strategy": "parent_child",
        "query": clean_query,
        "backend": backend,
        "retrieved_children": retrieved_children[:candidate_k],
        "results": results,
        "expanded_context": "\n\n---\n\n".join(passages),
        "stored_vectors": count_namespace_vectors(COLLECTION_NAME, backend=backend),
        **stats,
        "latency_ms": round((time.perf_counter() - start) * 1000, 2),
    }
