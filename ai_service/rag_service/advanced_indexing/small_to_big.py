"""Small-to-Big Retrieval using dynamic neighboring chunk expansion.

Key concepts for learning:
- Fixed parent vs. dynamic expansion:
  - Parent-Child always returns the predefined parent block.
  - Small-to-Big retrieves a small chunk at index `i` and expands dynamically
    to `[i - expansion_size, i + expansion_size]` within the **same document
    and same section** — never crossing into unrelated policies.
- Merging overlapping ranges:
  - If chunks #2 and #4 are both matched with `expansion_size=1`, their ranges
    `[1, 3]` and `[3, 5]` overlap and merge into `[1, 5]` with zero duplicate text.
"""

from __future__ import annotations

import time
from typing import Any, Callable

from rag_service.advanced_indexing.document_store import (
    MAX_EXPANDED_CONTEXT_CHARS,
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

COLLECTION_NAME = safe_collection_name("small_to_big")
STORE_NAME = "small_to_big"


def build_ordered_small_chunks(
    doc: dict[str, Any],
    *,
    chunk_size: int = 400,
    chunk_overlap: int = 50,
) -> list[dict[str, Any]]:
    """Split a document into sequentially indexed small chunks tagged with section."""
    chunks: list[dict[str, Any]] = []
    global_idx = 0
    for sec in split_into_sections(doc):
        pieces = fixed_size_chunking(sec["content"], chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for sec_idx, text in enumerate(pieces):
            global_idx += 1
            chunks.append(
                {
                    "chunk_id": f"{doc['document_id']}-STB{global_idx:03d}",
                    "document_id": doc["document_id"],
                    "filename": doc["filename"],
                    "category": doc["category"],
                    "section_id": sec["section_id"],
                    "section": sec["section"],
                    "page_number": sec["page_number"],
                    "section_chunk_index": sec_idx,
                    "content": text,
                }
            )
    return chunks


def index_small_to_big(
    *,
    chunk_size: int = 400,
    chunk_overlap: int = 50,
    force_reindex: bool = False,
    backend: str = "qdrant",
    document_ids: list[str] | None = None,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
) -> dict[str, Any]:
    """Index ordered small chunks (shared baseline for flat and small_to_big)."""
    start = time.perf_counter()
    store = JsonDocumentStore(STORE_NAME)
    data = store.load()
    corpus = load_knowledge_corpus(document_ids)
    current_ids = {d["document_id"] for d in corpus}

    doc_versions: dict[str, str] = data["doc_versions"]
    records: dict[str, dict[str, Any]] = data["records"]  # chunk_id -> chunk
    removed_docs = set(doc_versions.keys()) - current_ids if document_ids is None else set()

    config_tag = f"{chunk_size}:{chunk_overlap}"
    changed_docs: list[dict[str, Any]] = []
    skipped = 0
    for doc in corpus:
        vkey = f"{doc['content_hash']}:{config_tag}"
        if not force_reindex and doc_versions.get(doc["document_id"]) == vkey:
            skipped += 1
        else:
            changed_docs.append(doc)

    remove_ids = removed_docs | {d["document_id"] for d in changed_docs}
    if remove_ids:
        records = {cid: c for cid, c in records.items() if c["document_id"] not in remove_ids}
        for rid in removed_docs:
            doc_versions.pop(rid, None)

    new_chunks: list[dict[str, Any]] = []
    for doc in changed_docs:
        chunks = build_ordered_small_chunks(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for c in chunks:
            records[c["chunk_id"]] = c
        new_chunks.extend(chunks)
        doc_versions[doc["document_id"]] = f"{doc['content_hash']}:{config_tag}"

    embed_stats = {"cache_hits": 0, "api_embedded": 0, "api_calls": 0}
    points: list[dict[str, Any]] = []
    if new_chunks:
        vectors, embed_stats = cached_embed_documents([c["content"] for c in new_chunks], embed_fn=embed_fn)
        for c, vec in zip(new_chunks, vectors):
            points.append({"id": deterministic_point_id(COLLECTION_NAME, c["chunk_id"]), "vector": vec, "payload": c})

    total_vectors = upsert_namespace_vectors(
        COLLECTION_NAME, points, backend=backend, remove_document_ids=remove_ids or None
    )
    data["doc_versions"] = doc_versions
    data["records"] = records
    store.save(data)
    return {
        "strategy": "small_to_big",
        "collection": COLLECTION_NAME,
        "backend": backend,
        "indexed_documents": len(changed_docs),
        "skipped_documents": skipped,
        "removed_documents": len(removed_docs),
        "chunks_indexed": len(new_chunks),
        "stored_vectors": total_vectors,
        "embedding_stats": embed_stats,
        "indexing_latency_ms": round((time.perf_counter() - start) * 1000, 2),
    }


def merge_index_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or directly adjacent inclusive index intervals."""
    if not ranges:
        return []
    ordered = sorted(ranges)
    merged = [ordered[0]]
    for s, e in ordered[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e + 1:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return merged


def flat_chunk_search(
    query: str,
    top_k: int = 5,
    *,
    backend: str = "qdrant",
    embed_query_fn: Callable[[str], list[float]] | None = None,
) -> dict[str, Any]:
    """Direct flat small-chunk retrieval (baseline without context expansion)."""
    start = time.perf_counter()
    clean = query.strip()
    if not clean:
        raise ValueError("Query cannot be empty.")
    qvec = cached_embed_query(clean, embed_query_fn=embed_query_fn)
    hits = search_namespace_vectors(COLLECTION_NAME, qvec, top_k=top_k, backend=backend)
    results = [{**h["payload"], "score": h["score"], "rank": h["rank"]} for h in hits]
    passages = [r["content"] for r in results]
    return {
        "strategy": "flat",
        "query": clean,
        "backend": backend,
        "results": results,
        "expanded_context": "\n\n---\n\n".join(passages),
        "stored_vectors": count_namespace_vectors(COLLECTION_NAME, backend=backend),
        **compute_context_stats(passages),
        "latency_ms": round((time.perf_counter() - start) * 1000, 2),
    }


def small_to_big_search(
    query: str,
    top_k: int = 5,
    expansion_size: int = 1,
    *,
    max_expanded_chars: int = MAX_EXPANDED_CONTEXT_CHARS,
    backend: str = "qdrant",
    embed_query_fn: Callable[[str], list[float]] | None = None,
) -> dict[str, Any]:
    """Retrieve small chunks and merge neighboring chunks within the same document/section."""
    if expansion_size < 0 or expansion_size > 5:
        raise ValueError("expansion_size must be between 0 and 5.")
    start = time.perf_counter()
    clean = query.strip()
    if not clean:
        raise ValueError("Query cannot be empty.")

    store = JsonDocumentStore(STORE_NAME)
    records: dict[str, dict[str, Any]] = store.load()["records"]

    # Group chunks by (document_id, section_id) to enforce strict boundaries.
    by_section: dict[tuple[str, str], dict[int, dict[str, Any]]] = {}
    for ch in records.values():
        key = (ch["document_id"], ch["section_id"])
        by_section.setdefault(key, {})[int(ch["section_chunk_index"])] = ch

    qvec = cached_embed_query(clean, embed_query_fn=embed_query_fn)
    hits = search_namespace_vectors(COLLECTION_NAME, qvec, top_k=top_k, backend=backend)

    # Collect expanded windows per (document_id, section_id)
    section_windows: dict[tuple[str, str], list[tuple[int, int]]] = {}
    section_hits: dict[tuple[str, str], list[dict[str, Any]]] = {}
    retrieved_children: list[dict[str, Any]] = []

    for hit in hits:
        p = hit["payload"]
        key = (p["document_id"], p["section_id"])
        sec_map = by_section.get(key, {})
        if not sec_map:
            continue
        idx = int(p["section_chunk_index"])
        min_idx, max_idx = min(sec_map.keys()), max(sec_map.keys())
        win = (max(min_idx, idx - expansion_size), min(max_idx, idx + expansion_size))
        section_windows.setdefault(key, []).append(win)
        hit_rec = {**p, "score": hit["score"], "child_rank": hit["rank"]}
        section_hits.setdefault(key, []).append(hit_rec)
        retrieved_children.append(hit_rec)

    results: list[dict[str, Any]] = []
    for key, raw_ranges in section_windows.items():
        sec_map = by_section[key]
        merged = merge_index_ranges(raw_ranges)
        sec_anchors = section_hits[key]
        for r_start, r_end in merged:
            indices = [i for i in range(r_start, r_end + 1) if i in sec_map]
            anchors = [a for a in sec_anchors if r_start <= int(a["section_chunk_index"]) <= r_end]
            best_score = max((a["score"] for a in anchors), default=0.0)
            text = _stitch_overlapping_chunks([sec_map[i]["content"] for i in indices])
            clipped, truncated = clip_context(text, max_expanded_chars)
            sample = sec_map[indices[0]]
            results.append(
                {
                    "document_id": sample["document_id"],
                    "filename": sample["filename"],
                    "category": sample["category"],
                    "section_id": sample["section_id"],
                    "section": sample["section"],
                    "page_number": sample["page_number"],
                    "expanded_range": [r_start, r_end],
                    "chunk_ids": [sec_map[i]["chunk_id"] for i in indices],
                    "anchor_chunk_ids": [a["chunk_id"] for a in anchors],
                    "content": clipped,
                    "truncated": truncated,
                    "score": round(best_score, 6),
                }
            )

    results.sort(key=lambda r: (-r["score"], r["document_id"], r["expanded_range"][0]))
    for rank, item in enumerate(results, start=1):
        item["rank"] = rank

    passages = [r["content"] for r in results]
    return {
        "strategy": "small_to_big",
        "query": clean,
        "expansion_size": expansion_size,
        "backend": backend,
        "retrieved_children": retrieved_children,
        "results": results,
        "expanded_context": "\n\n---\n\n".join(passages),
        "stored_vectors": count_namespace_vectors(COLLECTION_NAME, backend=backend),
        **compute_context_stats(passages),
        "latency_ms": round((time.perf_counter() - start) * 1000, 2),
    }


def _stitch_overlapping_chunks(parts: list[str], overlap_probe: int = 80) -> str:
    """Join adjacent chunks while trimming exact suffix/prefix overlap when present."""
    if not parts:
        return ""
    merged = parts[0]
    for nxt in parts[1:]:
        max_len = min(overlap_probe, len(merged), len(nxt))
        trimmed = nxt
        for k in range(max_len, 10, -1):
            if merged.endswith(nxt[:k]):
                trimmed = nxt[k:]
                break
        if trimmed:
            sep = "" if merged.endswith((" ", "\n")) or trimmed.startswith((" ", "\n")) else " "
            merged = f"{merged}{sep}{trimmed.strip()}"
    return merged.strip()
