"""Sparse retrieval pipeline reusing existing CloudDesk document chunks."""

from __future__ import annotations

import hashlib
import math
import time
from typing import Any

from rag_service.ingestion.pipeline import DOCUMENT_REGISTRY, chunk_document
from rag_service.sparse_retrieval.bm25 import BM25Retriever
from rag_service.sparse_retrieval.tfidf import TFIDFRetriever

_chunk_map: dict[str, dict[str, Any]] = {}
_tfidf_retriever = TFIDFRetriever()
_bm25_retriever = BM25Retriever()
_corpus_hash: str | None = None
_last_index_time_ms: float = 0.0


def _load_all_chunks() -> tuple[dict[str, dict[str, Any]], str]:
    """Load and chunk D001..D007 using recursive chunking (size=500, overlap=80)."""
    chunks: dict[str, dict[str, Any]] = {}
    hasher = hashlib.sha256()
    for doc_id in sorted(DOCUMENT_REGISTRY):
        res = chunk_document(doc_id, strategy="recursive", chunk_size=500, chunk_overlap=80)
        hasher.update(res["content_hash"].encode("utf-8"))
        for ch in res["chunks"]:
            chunks[ch["chunk_id"]] = ch
    return chunks, hasher.hexdigest()


def ensure_sparse_indexes(*, force_rebuild: bool = False) -> float:
    """Build or rebuild TF-IDF and BM25 indexes when source chunks change."""
    global _chunk_map, _tfidf_retriever, _bm25_retriever, _corpus_hash, _last_index_time_ms

    chunks, current_hash = _load_all_chunks()
    if not force_rebuild and _corpus_hash == current_hash and _chunk_map:
        return _last_index_time_ms

    start = time.perf_counter()
    texts = {
        cid: f"{ch['filename']} {ch['section']} {ch['content']}"
        for cid, ch in chunks.items()
    }
    _tfidf_retriever = TFIDFRetriever()
    _tfidf_retriever.fit(texts)
    _bm25_retriever = BM25Retriever(k1=1.5, b=0.75)
    _bm25_retriever.fit(texts)
    _chunk_map = chunks
    _corpus_hash = current_hash
    _last_index_time_ms = round((time.perf_counter() - start) * 1000, 2)
    return _last_index_time_ms


def _format_hits(hits: list[tuple[str, float]], metric: str) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for rank, (chunk_id, score) in enumerate(hits, start=1):
        ch = _chunk_map[chunk_id]
        results.append(
            {
                "rank": rank,
                "chunk_id": chunk_id,
                "document_id": ch["document_id"],
                "filename": ch["filename"],
                "category": ch["category"],
                "section": ch["section"],
                "content": ch["content"],
                "score": score,
                "metric": metric,
            }
        )
    return results


def search_tfidf(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    ensure_sparse_indexes()
    return _format_hits(_tfidf_retriever.search(query, top_k=top_k), "tfidf_cosine")


def search_bm25(
    query: str,
    top_k: int = 5,
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[dict[str, Any]]:
    ensure_sparse_indexes()
    return _format_hits(_bm25_retriever.search(query, top_k=top_k, k1=k1, b=b), "bm25_okapi")


def get_vocabulary_stats() -> dict[str, Any]:
    ensure_sparse_indexes()
    stats = _bm25_retriever.index.vocabulary_stats()
    stats["index_build_ms"] = _last_index_time_ms
    return stats


def get_term_info(term: str) -> dict[str, Any]:
    ensure_sparse_indexes()
    t = term.strip().lower()
    if not t:
        raise ValueError("Term cannot be empty.")
    posting = _bm25_retriever.index.lookup(t)
    df = len(posting)
    n = _bm25_retriever.index.total_docs
    standard_idf = math.log(n / df) if df > 0 and n > 0 else 0.0
    smoothed_idf = math.log((1.0 + n) / (1.0 + df)) + 1.0 if n > 0 else 0.0
    return {
        "term": t,
        "total_term_frequency": sum(posting.values()),
        "document_frequency": df,
        "standard_idf": round(standard_idf, 6),
        "smoothed_idf": round(smoothed_idf, 6),
        "bm25_idf": round(_bm25_retriever.idf(t), 6),
        "posting_list": posting,
    }


def _chunk_keyword_search(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    ensure_sparse_indexes()
    from rag_service.sparse_retrieval.tokenizer import tokenize

    q_words = set(tokenize(query))
    scored: list[tuple[str, float]] = []
    for cid, ch in _chunk_map.items():
        d_words = set(tokenize(f"{ch['filename']} {ch['content']}"))
        overlap = len(q_words & d_words)
        if overlap > 0:
            scored.append((cid, round(overlap / len(q_words), 4)))
    scored.sort(key=lambda item: item[1], reverse=True)
    return _format_hits(scored[:top_k], "keyword_overlap")


def compare_all_retrievers(query: str, top_k: int = 5) -> dict[str, Any]:
    """Compare keyword, TF-IDF, BM25, and dense Qdrant search (no cross-scale score comparison)."""
    ensure_sparse_indexes()
    clean_q = query.strip()
    if not clean_q:
        raise ValueError("Search query cannot be empty.")

    t0 = time.perf_counter()
    kw_res = _chunk_keyword_search(clean_q, top_k=top_k)
    kw_ms = round((time.perf_counter() - t0) * 1000, 3)

    t1 = time.perf_counter()
    tfidf_res = search_tfidf(clean_q, top_k=top_k)
    tfidf_ms = round((time.perf_counter() - t1) * 1000, 3)

    t2 = time.perf_counter()
    bm25_res = search_bm25(clean_q, top_k=top_k)
    bm25_ms = round((time.perf_counter() - t2) * 1000, 3)

    # Dense Qdrant search (report cleanly if unavailable on this machine).
    t3 = time.perf_counter()
    try:
        from rag_service.vector_store import search as qdrant_search

        dense_results = qdrant_search(clean_q, top_k=top_k)
        dense_error = None
    except Exception as exc:
        dense_results = []
        dense_error = str(exc)
    dense_ms = round((time.perf_counter() - t3) * 1000, 3)

    return {
        "query": clean_q,
        "note": (
            "Do NOT compare raw scores across algorithms directly; "
            "keyword overlap is [0,1], TF-IDF cosine is [0,1], BM25 is unbounded >=0."
        ),
        "keyword": {"latency_ms": kw_ms, "results": kw_res},
        "tfidf": {"latency_ms": tfidf_ms, "results": tfidf_res},
        "bm25": {"latency_ms": bm25_ms, "results": bm25_res},
        "dense_qdrant": {
            "latency_ms": dense_ms,
            "results": dense_results,
            "error": dense_error,
        },
    }
