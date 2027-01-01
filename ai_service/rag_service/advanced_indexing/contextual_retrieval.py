"""Contextual Retrieval architecture (contextualized dense + contextualized BM25).

Key concepts for learning:
- Lost-context problem:
  - A standalone chunk like "Requests must be submitted within 30 days." does not
    say *which* request or *which* product policy it belongs to.
- Contextual enrichment:
  - An LLM reads the source document + chunk and writes a 1-2 sentence prefix
    explaining where the chunk sits. That prefix is prepended ONLY for indexing
    (dense embeddings + BM25).
- Evidence integrity:
  - `original_content` is stored separately from `contextual_description`.
  - During RAG answer generation, ONLY `original_content` is passed as
    authoritative policy evidence — never the generated prefix.
- Policy guard & caching:
  - Descriptions are cached by SHA-256 `(doc_hash, chunk_hash, model)`.
  - A lightweight validator flags any new numbers/codes absent from the source
    document so hallucinated policy terms never sneak into the index.
"""

from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable

import config
from rag_service.advanced_indexing.document_store import (
    MAX_CONCURRENT_CALLS,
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
    upsert_namespace_vectors,
)
from rag_service.advanced_indexing.small_to_big import build_ordered_small_chunks
from rag_service.sparse_retrieval.bm25 import BM25Retriever

COLLECTION_NAME = safe_collection_name("contextual")
STORE_NAME = "contextual"

CONTEXT_SYSTEM_PROMPT = (
    "You are a concise document-indexing assistant for CloudDesk. "
    "Write ONE short sentence (max 35 words) placing the given chunk within its "
    "source document and section so search engines understand its topic. "
    "Rules: use ONLY facts explicitly present in the document; do NOT invent "
    "numbers, timelines, exceptions, fees, or policy claims. Return ONLY the sentence."
)

_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?%?\b")
_CODE_RE = re.compile(r"\b[A-Z]{2,}-\d+\b")


def validate_contextual_description(description: str, source_document: str) -> list[str]:
    """Flag numbers or error/payment codes introduced in the description but absent from source."""
    warnings: list[str] = []
    src_nums = set(_NUMBER_RE.findall(source_document))
    for num in _NUMBER_RE.findall(description):
        if num not in src_nums:
            warnings.append(f"Unsupported number '{num}' not found in source document.")
    src_codes = set(_CODE_RE.findall(source_document))
    for code in _CODE_RE.findall(description):
        if code not in src_codes:
            warnings.append(f"Unsupported identifier '{code}' not found in source document.")
    return warnings


def _safe_header_prefix(doc: dict[str, Any], chunk: dict[str, Any]) -> str:
    return (
        f"This excerpt is from CloudDesk '{doc['title']}' "
        f"(category: {doc['category']}, section: {chunk['section']})."
    )


def _generate_chunk_context(
    doc: dict[str, Any],
    chunk: dict[str, Any],
    *,
    llm_fn: Callable[[str, str], tuple[str, dict[str, Any]]] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Generate and validate a contextual prefix for a single chunk."""
    user_prompt = (
        f"Document title: {doc['title']}\n"
        f"Document excerpt:\n{doc['content'][:3000]}\n\n"
        f"Section: {chunk['section']}\n"
        f"Chunk:\n{chunk['content']}"
    )
    fn = llm_fn or (lambda sys_p, usr_p: call_indexing_llm(sys_p, usr_p, temperature=0.0, max_tokens=120))
    raw_desc, meta = fn(CONTEXT_SYSTEM_PROMPT, user_prompt)
    cleaned = " ".join(raw_desc.strip().split())
    warnings = validate_contextual_description(cleaned, doc["content"])
    if not cleaned or warnings:
        # Reject suspicious description and fall back to deterministic header metadata.
        return _safe_header_prefix(doc, chunk), {
            **meta,
            "fallback_used": True,
            "validation_warnings": warnings,
        }
    return cleaned, {**meta, "fallback_used": False, "validation_warnings": []}


def index_contextual(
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
    """Generate cached contextual descriptions and build dense + BM25 contextual indexes."""
    start = time.perf_counter()
    store = JsonDocumentStore(STORE_NAME)
    data = store.load()
    corpus = load_knowledge_corpus(document_ids)
    current_ids = {d["document_id"] for d in corpus}

    doc_versions: dict[str, str] = data["doc_versions"]
    records: dict[str, dict[str, Any]] = data["records"]
    desc_cache: dict[str, dict[str, Any]] = data["cache"]
    removed_docs = set(doc_versions.keys()) - current_ids if document_ids is None else set()

    model_tag = (config.NVIDIA_MODEL or "unconfigured").strip() if use_llm else "header_only"
    config_tag = f"{chunk_size}:{chunk_overlap}:{model_tag}"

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

    pending: list[tuple[dict[str, Any], dict[str, Any], str]] = []
    new_records: list[dict[str, Any]] = []
    llm_calls = 0
    cache_hits = 0
    validation_fallbacks = 0

    for doc in changed_docs:
        chunks = build_ordered_small_chunks(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for ch in chunks:
            cache_key = sha256_text(f"{doc['content_hash']}:{sha256_text(ch['content'])}:{model_tag}")
            if cache_key in desc_cache and not force_reindex:
                cached = desc_cache[cache_key]
                cache_hits += 1
                new_records.append(
                    _assemble_contextual_record(ch, cached["description"], cached.get("warnings", []), cached.get("fallback_used", False))
                )
            elif not use_llm:
                prefix = _safe_header_prefix(doc, ch)
                desc_cache[cache_key] = {"description": prefix, "warnings": [], "fallback_used": False}
                new_records.append(_assemble_contextual_record(ch, prefix, [], False))
            else:
                pending.append((doc, ch, cache_key))

    if pending:
        with ThreadPoolExecutor(max_workers=MAX_CONCURRENT_CALLS) as pool:
            future_map = {
                pool.submit(_generate_chunk_context, doc, ch, llm_fn=llm_fn): (doc, ch, ckey)
                for doc, ch, ckey in pending
            }
            for fut in as_completed(future_map):
                doc, ch, ckey = future_map[fut]
                desc, meta = fut.result()
                llm_calls += 1
                warns = meta.get("validation_warnings", [])
                fb = meta.get("fallback_used", False)
                if fb:
                    validation_fallbacks += 1
                desc_cache[ckey] = {"description": desc, "warnings": warns, "fallback_used": fb}
                new_records.append(_assemble_contextual_record(ch, desc, warns, fb))

    for rec in new_records:
        records[rec["chunk_id"]] = rec
    for doc in changed_docs:
        doc_versions[doc["document_id"]] = f"{doc['content_hash']}:{config_tag}"

    embed_stats = {"cache_hits": 0, "api_embedded": 0, "api_calls": 0}
    points: list[dict[str, Any]] = []
    if new_records:
        vectors, embed_stats = cached_embed_documents(
            [r["enriched_content"] for r in new_records],
            embed_fn=embed_fn,
        )
        for rec, vec in zip(new_records, vectors):
            points.append(
                {
                    "id": deterministic_point_id(COLLECTION_NAME, rec["chunk_id"]),
                    "vector": vec,
                    "payload": {
                        "chunk_id": rec["chunk_id"],
                        "document_id": rec["document_id"],
                        "filename": rec["filename"],
                        "category": rec["category"],
                        "section": rec["section"],
                        "page_number": rec["page_number"],
                        "original_content": rec["original_content"],
                        "contextual_description": rec["contextual_description"],
                    },
                }
            )

    total_vectors = upsert_namespace_vectors(
        COLLECTION_NAME, points, backend=backend, remove_document_ids=remove_ids or None
    )
    data["doc_versions"] = doc_versions
    data["records"] = records
    data["cache"] = desc_cache
    store.save(data)

    return {
        "strategy": "contextual",
        "collection": COLLECTION_NAME,
        "backend": backend,
        "indexed_documents": len(changed_docs),
        "skipped_documents": skipped,
        "removed_documents": len(removed_docs),
        "chunks_indexed": len(new_records),
        "llm_calls": llm_calls,
        "context_cache_hits": cache_hits,
        "validation_fallbacks": validation_fallbacks,
        "stored_vectors": total_vectors,
        "embedding_stats": embed_stats,
        "indexing_latency_ms": round((time.perf_counter() - start) * 1000, 2),
    }


def _assemble_contextual_record(
    chunk: dict[str, Any],
    description: str,
    warnings: list[str],
    fallback_used: bool,
) -> dict[str, Any]:
    original = chunk["content"]
    return {
        **chunk,
        "original_content": original,
        "contextual_description": description,
        "enriched_content": f"{description}\n\n{original}",
        "validation_warnings": warnings,
        "description_fallback_used": fallback_used,
    }


def _build_contextual_bm25(records: dict[str, dict[str, Any]]) -> BM25Retriever:
    docs = {
        rec["chunk_id"]: rec["enriched_content"]
        for rec in records.values()
    }
    bm25 = BM25Retriever(k1=1.5, b=0.75)
    if docs:
        bm25.fit(docs)
    return bm25


def contextual_search(
    query: str,
    top_k: int = 5,
    *,
    candidate_k: int = 20,
    rrf_k: int = 60,
    max_expanded_chars: int = MAX_EXPANDED_CONTEXT_CHARS,
    backend: str = "qdrant",
    embed_query_fn: Callable[[str], list[float]] | None = None,
) -> dict[str, Any]:
    """Hybrid search over contextualized BM25 + dense vectors; returns ORIGINAL content."""
    start = time.perf_counter()
    clean = query.strip()
    if not clean:
        raise ValueError("Query cannot be empty.")

    store = JsonDocumentStore(STORE_NAME)
    records: dict[str, dict[str, Any]] = store.load()["records"]

    # 1. Contextualized dense retrieval
    qvec = cached_embed_query(clean, embed_query_fn=embed_query_fn)
    dense_hits = search_namespace_vectors(
        COLLECTION_NAME, qvec, top_k=max(top_k, candidate_k), backend=backend
    )

    # 2. Contextualized BM25 retrieval
    bm25 = _build_contextual_bm25(records)
    sparse_hits = bm25.search(clean, top_k=max(top_k, candidate_k)) if records else []

    # 3. Reciprocal Rank Fusion
    rrf_scores: dict[str, float] = {}
    dense_info: dict[str, tuple[int, float]] = {}
    sparse_info: dict[str, tuple[int, float]] = {}

    for h in dense_hits:
        cid = h["payload"]["chunk_id"]
        dense_info[cid] = (h["rank"], h["score"])
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + h["rank"])

    for rank, (cid, score) in enumerate(sparse_hits, start=1):
        sparse_info[cid] = (rank, float(score))
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

    ranked_ids = sorted(rrf_scores.keys(), key=lambda cid: (-rrf_scores[cid], cid))[:top_k]
    results: list[dict[str, Any]] = []
    for rank, cid in enumerate(ranked_ids, start=1):
        rec = records.get(cid, {})
        orig = rec.get("original_content", "")
        clipped, _ = clip_context(orig, max_expanded_chars)
        d_rank, d_score = dense_info.get(cid, (None, None))
        s_rank, s_score = sparse_info.get(cid, (None, None))
        results.append(
            {
                "rank": rank,
                "chunk_id": cid,
                "document_id": rec.get("document_id"),
                "filename": rec.get("filename"),
                "category": rec.get("category"),
                "section": rec.get("section"),
                "page_number": rec.get("page_number"),
                # Authoritative evidence is ALWAYS the original document text:
                "content": clipped,
                "contextual_description": rec.get("contextual_description"),
                "bm25_rank": s_rank,
                "bm25_score": s_score,
                "dense_rank": d_rank,
                "dense_score": d_score,
                "score": round(rrf_scores[cid], 6),
                "authoritative_source": "original_content",
            }
        )

    passages = [r["content"] for r in results]
    return {
        "strategy": "contextual",
        "query": clean,
        "backend": backend,
        "results": results,
        "expanded_context": "\n\n---\n\n".join(passages),
        "stored_vectors": count_namespace_vectors(COLLECTION_NAME, backend=backend),
        **compute_context_stats(passages),
        "latency_ms": round((time.perf_counter() - start) * 1000, 2),
    }
