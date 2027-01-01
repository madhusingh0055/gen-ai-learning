"""Sentence Window Retrieval architecture.

Key concepts for learning:
- Ultra-fine indexing:
  - Embedding a single sentence gives razor-sharp topical matching because no
    unrelated sentences dilute the vector.
- Context window restoration:
  - Returning only one sentence loses prerequisites and exceptions. We expand
    each matched sentence at position `p` to `[p - window_size, p + window_size]`
    within the same document and section, merging overlapping windows cleanly.
"""

from __future__ import annotations

import time
from typing import Any, Callable

from rag_service.advanced_indexing.document_store import (
    MAX_EXPANDED_CONTEXT_CHARS,
    MAX_SENTENCE_WINDOW_SIZE,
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
from rag_service.advanced_indexing.small_to_big import merge_index_ranges
from rag_service.ingestion.chunkers import split_sentences

COLLECTION_NAME = safe_collection_name("sentence_window")
STORE_NAME = "sentence_window"


def build_sentence_records(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Split a document into sentence records with positional and neighbor metadata."""
    records: list[dict[str, Any]] = []
    global_pos = 0
    for sec in split_into_sections(doc):
        # Clean markdown lines gently before splitting sentences.
        sentences = split_sentences(sec["content"].replace("\n", " "))
        sec_ids = [f"{doc['document_id']}-S{global_pos + i + 1:04d}" for i in range(len(sentences))]
        for sec_idx, text in enumerate(sentences):
            global_pos += 1
            sid = sec_ids[sec_idx]
            records.append(
                {
                    "sentence_id": sid,
                    "chunk_id": sid,
                    "document_id": doc["document_id"],
                    "filename": doc["filename"],
                    "category": doc["category"],
                    "section_id": sec["section_id"],
                    "section": sec["section"],
                    "page_number": sec["page_number"],
                    "sentence_position": sec_idx,
                    "global_position": global_pos - 1,
                    "prev_sentence_id": sec_ids[sec_idx - 1] if sec_idx > 0 else None,
                    "next_sentence_id": sec_ids[sec_idx + 1] if sec_idx + 1 < len(sec_ids) else None,
                    "content": text,
                }
            )
    return records


def index_sentence_window(
    *,
    force_reindex: bool = False,
    backend: str = "qdrant",
    document_ids: list[str] | None = None,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
) -> dict[str, Any]:
    """Embed individual sentences and persist neighbor metadata in JSON."""
    start = time.perf_counter()
    store = JsonDocumentStore(STORE_NAME)
    data = store.load()
    corpus = load_knowledge_corpus(document_ids)
    current_ids = {d["document_id"] for d in corpus}

    doc_versions: dict[str, str] = data["doc_versions"]
    records: dict[str, dict[str, Any]] = data["records"]
    removed_docs = set(doc_versions.keys()) - current_ids if document_ids is None else set()

    changed_docs: list[dict[str, Any]] = []
    skipped = 0
    for doc in corpus:
        if not force_reindex and doc_versions.get(doc["document_id"]) == doc["content_hash"]:
            skipped += 1
        else:
            changed_docs.append(doc)

    remove_ids = removed_docs | {d["document_id"] for d in changed_docs}
    if remove_ids:
        records = {sid: r for sid, r in records.items() if r["document_id"] not in remove_ids}
        for rid in removed_docs:
            doc_versions.pop(rid, None)

    new_sents: list[dict[str, Any]] = []
    for doc in changed_docs:
        sents = build_sentence_records(doc)
        for s in sents:
            records[s["sentence_id"]] = s
        new_sents.extend(sents)
        doc_versions[doc["document_id"]] = doc["content_hash"]

    embed_stats = {"cache_hits": 0, "api_embedded": 0, "api_calls": 0}
    points: list[dict[str, Any]] = []
    if new_sents:
        vectors, embed_stats = cached_embed_documents([s["content"] for s in new_sents], embed_fn=embed_fn)
        for s, vec in zip(new_sents, vectors):
            points.append({"id": deterministic_point_id(COLLECTION_NAME, s["sentence_id"]), "vector": vec, "payload": s})

    total_vectors = upsert_namespace_vectors(
        COLLECTION_NAME, points, backend=backend, remove_document_ids=remove_ids or None
    )
    data["doc_versions"] = doc_versions
    data["records"] = records
    store.save(data)
    return {
        "strategy": "sentence_window",
        "collection": COLLECTION_NAME,
        "backend": backend,
        "indexed_documents": len(changed_docs),
        "skipped_documents": skipped,
        "removed_documents": len(removed_docs),
        "sentences_indexed": len(new_sents),
        "stored_vectors": total_vectors,
        "embedding_stats": embed_stats,
        "indexing_latency_ms": round((time.perf_counter() - start) * 1000, 2),
    }


def sentence_window_search(
    query: str,
    top_k: int = 5,
    window_size: int = 2,
    *,
    max_expanded_chars: int = MAX_EXPANDED_CONTEXT_CHARS,
    backend: str = "qdrant",
    embed_query_fn: Callable[[str], list[float]] | None = None,
) -> dict[str, Any]:
    """Retrieve matching sentences and expand into merged surrounding sentence windows."""
    if window_size < 0 or window_size > MAX_SENTENCE_WINDOW_SIZE:
        raise ValueError(f"window_size must be between 0 and {MAX_SENTENCE_WINDOW_SIZE}.")
    start = time.perf_counter()
    clean = query.strip()
    if not clean:
        raise ValueError("Query cannot be empty.")

    store = JsonDocumentStore(STORE_NAME)
    records: dict[str, dict[str, Any]] = store.load()["records"]

    by_section: dict[tuple[str, str], dict[int, dict[str, Any]]] = {}
    for sent in records.values():
        key = (sent["document_id"], sent["section_id"])
        by_section.setdefault(key, {})[int(sent["sentence_position"])] = sent

    qvec = cached_embed_query(clean, embed_query_fn=embed_query_fn)
    hits = search_namespace_vectors(COLLECTION_NAME, qvec, top_k=top_k, backend=backend)

    section_windows: dict[tuple[str, str], list[tuple[int, int]]] = {}
    section_hits: dict[tuple[str, str], list[dict[str, Any]]] = {}
    retrieved_children: list[dict[str, Any]] = []

    for hit in hits:
        p = hit["payload"]
        key = (p["document_id"], p["section_id"])
        sec_map = by_section.get(key, {})
        if not sec_map:
            continue
        pos = int(p["sentence_position"])
        min_p, max_p = min(sec_map.keys()), max(sec_map.keys())
        win = (max(min_p, pos - window_size), min(max_p, pos + window_size))
        section_windows.setdefault(key, []).append(win)
        entry = {**p, "score": hit["score"], "child_rank": hit["rank"]}
        section_hits.setdefault(key, []).append(entry)
        retrieved_children.append(entry)

    results: list[dict[str, Any]] = []
    for key, raw_ranges in section_windows.items():
        sec_map = by_section[key]
        merged = merge_index_ranges(raw_ranges)
        sec_anchors = section_hits[key]
        for r_start, r_end in merged:
            positions = [pos for pos in range(r_start, r_end + 1) if pos in sec_map]
            anchors = [a for a in sec_anchors if r_start <= int(a["sentence_position"]) <= r_end]
            best_score = max((a["score"] for a in anchors), default=0.0)
            window_text = " ".join(sec_map[pos]["content"] for pos in positions)
            clipped, truncated = clip_context(window_text, max_expanded_chars)
            sample = sec_map[positions[0]]
            results.append(
                {
                    "document_id": sample["document_id"],
                    "filename": sample["filename"],
                    "category": sample["category"],
                    "section_id": sample["section_id"],
                    "section": sample["section"],
                    "page_number": sample["page_number"],
                    "window_range": [r_start, r_end],
                    "sentence_ids": [sec_map[pos]["sentence_id"] for pos in positions],
                    "anchor_sentences": [a["sentence_id"] for a in anchors],
                    "content": clipped,
                    "truncated": truncated,
                    "score": round(best_score, 6),
                }
            )

    results.sort(key=lambda r: (-r["score"], r["document_id"], r["window_range"][0]))
    for rank, item in enumerate(results, start=1):
        item["rank"] = rank

    passages = [r["content"] for r in results]
    return {
        "strategy": "sentence_window",
        "query": clean,
        "window_size": window_size,
        "backend": backend,
        "retrieved_children": retrieved_children,
        "results": results,
        "expanded_context": "\n\n---\n\n".join(passages),
        "stored_vectors": count_namespace_vectors(COLLECTION_NAME, backend=backend),
        **compute_context_stats(passages),
        "latency_ms": round((time.perf_counter() - start) * 1000, 2),
    }
