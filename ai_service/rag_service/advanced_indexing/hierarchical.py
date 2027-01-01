"""Hierarchical Document Indexing (3-level tree: docs -> sections -> chunks).

Key concepts for learning:
- Top-down retrieval:
  - Level 1: Document summaries (broad routing).
  - Level 2: Section summaries inside the top documents.
  - Level 3: Original verbatim chunks inside the top sections.
- Upper-level routing error risk:
  - If a document's summary omits a niche exception (e.g. "promotional plans"),
    Level 1 filtering can drop that document before Level 3 ever sees it!
  - Always monitor top-down vs. direct flat chunk fallback (`used_fallback`).
- RAPTOR concept (explained, NOT recursively clustered here):
  - RAPTOR builds a recursive tree by clustering similar chunks using embeddings,
    summarizing each cluster, and repeating bottom-up so both high-level themes
    and fine details live in one searchable hierarchy.
"""

from __future__ import annotations

import time
from typing import Any, Callable

import config
from rag_service.advanced_indexing.document_store import (
    MAX_EXPANDED_CONTEXT_CHARS,
    JsonDocumentStore,
    cached_embed_documents,
    cached_embed_query,
    call_indexing_llm,
    clip_context,
    compute_context_stats,
    count_namespace_vectors,
    deterministic_point_id,
    load_knowledge_corpus,
    safe_collection_name,
    search_namespace_vectors,
    sha256_text,
    split_into_sections,
    upsert_namespace_vectors,
)
from rag_service.ingestion.chunkers import fixed_size_chunking

L1_COLLECTION = safe_collection_name("hier_l1_docs")
L2_COLLECTION = safe_collection_name("hier_l2_sections")
L3_COLLECTION = safe_collection_name("hier_l3_chunks")
STORE_NAME = "hierarchical"

SUMMARY_SYSTEM_PROMPT = (
    "You are a technical summarizer for CloudDesk support documentation. "
    "Summarize the provided text in 2 concise sentences capturing the main topics, "
    "policies, and any exceptions mentioned. Do NOT invent new policies."
)


def explain_raptor() -> dict[str, Any]:
    """Conceptual overview of RAPTOR (not implemented as recursive clustering here)."""
    return {
        "name": "RAPTOR (Recursive Abstractive Processing for Tree-Organized Retrieval)",
        "how_it_works": [
            "Embed original document chunks.",
            "Cluster semantically similar chunks (e.g., GMM/UMAP clustering).",
            "Summarize each cluster with an LLM into a higher-level node.",
            "Recursively repeat clustering + summarization until a tree root forms.",
            "Query either top-down through tree levels or collapsed across all nodes.",
        ],
        "session_scope_note": (
            "This session implements a deterministic 3-level hierarchy "
            "(document -> section -> chunk). Recursive clustering is intentionally excluded."
        ),
    }


def _summarize_text(
    text: str,
    label: str,
    *,
    use_llm: bool,
    llm_fn: Callable[[str, str], tuple[str, dict[str, Any]]] | None,
) -> str:
    if not use_llm:
        flat = " ".join(text.split())
        return f"{label}: {flat[:280]}"
    fn = llm_fn or (lambda s, u: call_indexing_llm(s, u, temperature=0.0, max_tokens=160))
    summary, _ = fn(SUMMARY_SYSTEM_PROMPT, f"Title: {label}\n\n{text[:3000]}")
    return summary.strip() or f"{label}: {text[:240]}"


def index_hierarchical(
    *,
    chunk_size: int = 400,
    chunk_overlap: int = 50,
    force_reindex: bool = False,
    backend: str = "qdrant",
    document_ids: list[str] | None = None,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    llm_fn: Callable[[str, str], tuple[str, dict[str, Any]]] | None = None,
    use_llm: bool = True,
) -> dict[str, Any]:
    """Build the 3-level hierarchy (L1 doc summary, L2 section summary, L3 chunks)."""
    start = time.perf_counter()
    store = JsonDocumentStore(STORE_NAME)
    data = store.load()
    corpus = load_knowledge_corpus(document_ids)
    current_ids = {d["document_id"] for d in corpus}

    doc_versions: dict[str, str] = data["doc_versions"]
    nodes: dict[str, dict[str, Any]] = data["records"]  # id -> {level, ...}
    summary_cache: dict[str, str] = data["cache"]
    removed_docs = set(doc_versions.keys()) - current_ids if document_ids is None else set()

    model_tag = (config.NVIDIA_MODEL or "unconfigured").strip() if use_llm else "extractive"
    config_tag = f"hier:{chunk_size}:{chunk_overlap}:{model_tag}"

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
        nodes = {nid: n for nid, n in nodes.items() if n["document_id"] not in remove_ids}
        for rid in removed_docs:
            doc_versions.pop(rid, None)

    l1_items: list[dict[str, Any]] = []
    l2_items: list[dict[str, Any]] = []
    l3_items: list[dict[str, Any]] = []
    llm_calls = 0
    cache_hits = 0

    for doc in changed_docs:
        dkey = sha256_text(f"L1:{doc['content_hash']}:{model_tag}")
        if dkey in summary_cache and not force_reindex:
            doc_summary = summary_cache[dkey]
            cache_hits += 1
        else:
            doc_summary = _summarize_text(doc["content"], doc["title"], use_llm=use_llm, llm_fn=llm_fn)
            if use_llm:
                llm_calls += 1
            summary_cache[dkey] = doc_summary

        l1_node = {
            "node_id": f"{doc['document_id']}-L1",
            "level": 1,
            "document_id": doc["document_id"],
            "filename": doc["filename"],
            "category": doc["category"],
            "title": doc["title"],
            "summary": doc_summary,
            "verified": False,
        }
        nodes[l1_node["node_id"]] = l1_node
        l1_items.append(l1_node)

        chunk_counter = 0
        for sec in split_into_sections(doc):
            skey = sha256_text(f"L2:{sec['content_hash']}:{model_tag}")
            if skey in summary_cache and not force_reindex:
                sec_summary = summary_cache[skey]
                cache_hits += 1
            else:
                sec_summary = _summarize_text(sec["content"], sec["section"], use_llm=use_llm, llm_fn=llm_fn)
                if use_llm:
                    llm_calls += 1
                summary_cache[skey] = sec_summary

            l2_node = {
                "node_id": sec["section_id"],
                "level": 2,
                "document_id": doc["document_id"],
                "section_id": sec["section_id"],
                "filename": doc["filename"],
                "category": doc["category"],
                "section": sec["section"],
                "page_number": sec["page_number"],
                "summary": sec_summary,
                "verified": False,
            }
            nodes[l2_node["node_id"]] = l2_node
            l2_items.append(l2_node)

            for c_text in fixed_size_chunking(sec["content"], chunk_size=chunk_size, chunk_overlap=chunk_overlap):
                chunk_counter += 1
                cid = f"{doc['document_id']}-H{chunk_counter:03d}"
                l3_node = {
                    "node_id": cid,
                    "chunk_id": cid,
                    "level": 3,
                    "document_id": doc["document_id"],
                    "section_id": sec["section_id"],
                    "filename": doc["filename"],
                    "category": doc["category"],
                    "section": sec["section"],
                    "page_number": sec["page_number"],
                    "content": c_text,
                    "verified": True,
                }
                nodes[cid] = l3_node
                l3_items.append(l3_node)

        doc_versions[doc["document_id"]] = f"{doc['content_hash']}:{config_tag}"

    embed_total = {"cache_hits": 0, "api_embedded": 0, "api_calls": 0}

    def _embed_and_upsert(col: str, items: list[dict[str, Any]], text_key: str) -> int:
        pts: list[dict[str, Any]] = []
        if items:
            vecs, stats = cached_embed_documents([it[text_key] for it in items], embed_fn=embed_fn)
            for k in embed_total:
                embed_total[k] += stats[k]
            for it, v in zip(items, vecs):
                pts.append({"id": deterministic_point_id(col, it["node_id"]), "vector": v, "payload": it})
        return upsert_namespace_vectors(col, pts, backend=backend, remove_document_ids=remove_ids or None)

    v1 = _embed_and_upsert(L1_COLLECTION, l1_items, "summary")
    v2 = _embed_and_upsert(L2_COLLECTION, l2_items, "summary")
    v3 = _embed_and_upsert(L3_COLLECTION, l3_items, "content")

    data["doc_versions"] = doc_versions
    data["records"] = nodes
    data["cache"] = summary_cache
    store.save(data)

    return {
        "strategy": "hierarchical",
        "collections": {"l1": L1_COLLECTION, "l2": L2_COLLECTION, "l3": L3_COLLECTION},
        "backend": backend,
        "indexed_documents": len(changed_docs),
        "skipped_documents": skipped,
        "removed_documents": len(removed_docs),
        "l1_docs": len(l1_items),
        "l2_sections": len(l2_items),
        "l3_chunks": len(l3_items),
        "llm_calls": llm_calls,
        "summary_cache_hits": cache_hits,
        "stored_vectors": v1 + v2 + v3,
        "embedding_stats": embed_total,
        "indexing_latency_ms": round((time.perf_counter() - start) * 1000, 2),
    }


def hierarchical_search(
    query: str,
    top_k: int = 5,
    *,
    top_docs: int = 3,
    top_sections: int = 5,
    allow_flat_fallback: bool = True,
    max_expanded_chars: int = MAX_EXPANDED_CONTEXT_CHARS,
    backend: str = "qdrant",
    embed_query_fn: Callable[[str], list[float]] | None = None,
) -> dict[str, Any]:
    """Top-down L1 (doc) -> L2 (section) -> L3 (original chunk) retrieval with fallback."""
    start = time.perf_counter()
    clean = query.strip()
    if not clean:
        raise ValueError("Query cannot be empty.")

    qvec = cached_embed_query(clean, embed_query_fn=embed_query_fn)

    # Level 1: select top documents
    l1_hits = search_namespace_vectors(L1_COLLECTION, qvec, top_k=top_docs, backend=backend)
    selected_doc_ids = [h["payload"]["document_id"] for h in l1_hits]

    # Level 2: select top sections restricted to selected documents
    l2_hits = (
        search_namespace_vectors(
            L2_COLLECTION,
            qvec,
            top_k=top_sections,
            backend=backend,
            filters={"document_id": selected_doc_ids},
        )
        if selected_doc_ids
        else []
    )
    selected_section_ids = [h["payload"]["section_id"] for h in l2_hits]

    # Level 3: retrieve original chunks inside selected sections
    l3_hits = (
        search_namespace_vectors(
            L3_COLLECTION,
            qvec,
            top_k=top_k,
            backend=backend,
            filters={"section_id": selected_section_ids},
        )
        if selected_section_ids
        else []
    )

    used_fallback = False
    if not l3_hits and allow_flat_fallback:
        used_fallback = True
        l3_hits = search_namespace_vectors(L3_COLLECTION, qvec, top_k=top_k, backend=backend)

    results: list[dict[str, Any]] = []
    for rank, h in enumerate(l3_hits, start=1):
        p = h["payload"]
        clipped, truncated = clip_context(p.get("content", ""), max_expanded_chars)
        results.append(
            {
                "rank": rank,
                "chunk_id": p.get("chunk_id"),
                "document_id": p.get("document_id"),
                "section_id": p.get("section_id"),
                "filename": p.get("filename"),
                "category": p.get("category"),
                "section": p.get("section"),
                "page_number": p.get("page_number"),
                "content": clipped,
                "truncated": truncated,
                "score": h["score"],
                "authoritative_source": "original_content",
            }
        )

    passages = [r["content"] for r in results]
    total_vecs = (
        count_namespace_vectors(L1_COLLECTION, backend=backend)
        + count_namespace_vectors(L2_COLLECTION, backend=backend)
        + count_namespace_vectors(L3_COLLECTION, backend=backend)
    )
    return {
        "strategy": "hierarchical",
        "query": clean,
        "backend": backend,
        "selected_documents": [
            {"document_id": h["payload"]["document_id"], "title": h["payload"].get("title"), "score": h["score"]}
            for h in l1_hits
        ],
        "selected_sections": [
            {"section_id": h["payload"]["section_id"], "section": h["payload"].get("section"), "score": h["score"]}
            for h in l2_hits
        ],
        "used_fallback": used_fallback,
        "results": results,
        "expanded_context": "\n\n---\n\n".join(passages),
        "stored_vectors": total_vecs,
        **compute_context_stats(passages),
        "latency_ms": round((time.perf_counter() - start) * 1000, 2),
    }
