"""LangChain @tool wrappers around existing CloudDesk retrieval & read-only business tools.

Security rule:
- ZERO business write tools are exposed here. Write requests MUST route to
  the Session 24 Human-in-the-Loop approval workflow.
"""

from __future__ import annotations

import time
from typing import Any

from langchain_core.tools import tool

from langchain_service.tools import (
    get_customer_details,
    get_customer_refunds,
    get_customer_tickets,
    get_payment_details,
    get_payment_history,
    get_refund_details,
)
from langgraph_service.agentic_rag.evidence_manager import make_evidence_item
from rag_service.advanced_indexing.multi_vector import multi_vector_search as _mv_search
from rag_service.advanced_indexing.parent_child import parent_child_search as _pc_search
from rag_service.advanced_indexing.sentence_window import sentence_window_search as _sw_search
from rag_service.advanced_retrieval.pipeline import AdvancedRetriever
from rag_service.hybrid_retrieval.retriever import HybridRetriever
from rag_service.semantic_search import keyword_search as _kw_search
from rag_service.semantic_search import semantic_search as _sem_search
from rag_service.sparse_retrieval.retriever import search_bm25 as _bm25_search


def _wrap_result(strategy: str, start: float, items: list[dict[str, Any]], error: str | None = None) -> dict[str, Any]:
    return {
        "strategy": strategy,
        "ok": error is None,
        "error": error,
        "latency_ms": round((time.perf_counter() - start) * 1000, 2),
        "count": len(items),
        "evidence": items,
    }


def _to_ev(strategy: str, raw_list: list[dict[str, Any]], *, source_type: str = "knowledge") -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for idx, r in enumerate(raw_list, start=1):
        out.append(
            make_evidence_item(
                evidence_id=f"{strategy.upper()[:3]}{idx:03d}",
                source_type=source_type,
                source_id=str(r.get("document_id") or r.get("id") or "unknown"),
                chunk_id=r.get("chunk_id") or r.get("parent_id"),
                content=str(r.get("content", "")),
                retrieval_strategy=strategy,
                relevance_score=float(r.get("score") or r.get("fusion_score") or r.get("rerank_score") or 0.0),
            )
        )
    return out


@tool
def semantic_search(query: str, top_k: int = 3) -> dict[str, Any]:
    """Search CloudDesk knowledge using dense semantic similarity (best for natural-language policies)."""
    t0 = time.perf_counter()
    try:
        hits = _sem_search(query, top_k=top_k)
        return _wrap_result("semantic_search", t0, _to_ev("semantic", hits))
    except Exception as exc:
        return _wrap_result("semantic_search", t0, [], str(exc))


@tool
def keyword_search(query: str, top_k: int = 3) -> dict[str, Any]:
    """Search CloudDesk knowledge using exact word-overlap matching."""
    t0 = time.perf_counter()
    try:
        hits = _kw_search(query, top_k=top_k)
        return _wrap_result("keyword_search", t0, _to_ev("keyword", hits))
    except Exception as exc:
        return _wrap_result("keyword_search", t0, [], str(exc))


@tool
def bm25_search(query: str, top_k: int = 3) -> dict[str, Any]:
    """Search CloudDesk knowledge using BM25 (best for exact error codes like ERR-401, PAY-102, versions)."""
    t0 = time.perf_counter()
    try:
        res = _bm25_search(query, top_k=top_k)
        return _wrap_result("bm25_search", t0, _to_ev("bm25", res.get("results", [])))
    except Exception as exc:
        return _wrap_result("bm25_search", t0, [], str(exc))


@tool
def hybrid_search(query: str, top_k: int = 4) -> dict[str, Any]:
    """Combine BM25 + dense retrieval with RRF (best for mixed conceptual + keyword queries)."""
    t0 = time.perf_counter()
    try:
        res = HybridRetriever().search(query, top_k=top_k, candidate_k=12, fusion_method="rrf", dense_backend="numpy")
        return _wrap_result("hybrid_search", t0, _to_ev("hybrid", res.get("results", [])))
    except Exception as exc:
        return _wrap_result("hybrid_search", t0, [], str(exc))


@tool
def parent_document_search(query: str, top_k: int = 3) -> dict[str, Any]:
    """Retrieve matching child chunks and expand to full parent policy sections (best for exceptions/conditions)."""
    t0 = time.perf_counter()
    try:
        res = _pc_search(query, top_k=top_k, backend="qdrant")
        return _wrap_result("parent_document_search", t0, _to_ev("parent_child", res.get("results", [])))
    except Exception as exc:
        return _wrap_result("parent_document_search", t0, [], str(exc))


@tool
def sentence_window_search(query: str, top_k: int = 3, window_size: int = 2) -> dict[str, Any]:
    """Match individual sentences and expand surrounding context window (best for precise facts in context)."""
    t0 = time.perf_counter()
    try:
        res = _sw_search(query, top_k=top_k, window_size=window_size, backend="qdrant")
        return _wrap_result("sentence_window_search", t0, _to_ev("sentence_window", res.get("results", [])))
    except Exception as exc:
        return _wrap_result("sentence_window_search", t0, [], str(exc))


@tool
def multi_vector_search(query: str, top_k: int = 3) -> dict[str, Any]:
    """Search original, title, summary, and question vectors per section (best for ambiguous conceptual queries)."""
    t0 = time.perf_counter()
    try:
        res = _mv_search(query, top_k=top_k, backend="qdrant")
        return _wrap_result("multi_vector_search", t0, _to_ev("multi_vector", res.get("results", [])))
    except Exception as exc:
        return _wrap_result("multi_vector_search", t0, [], str(exc))


@tool
def reranked_search(query: str, top_k: int = 4) -> dict[str, Any]:
    """Two-stage hybrid retrieval + reranking/MMR (best for large noisy candidate sets)."""
    t0 = time.perf_counter()
    try:
        res = AdvancedRetriever().search(query, candidate_k=15, top_k=top_k, rerank=True, use_mmr=True, dense_backend="numpy")
        return _wrap_result("reranked_search", t0, _to_ev("reranked", res.get("results", [])))
    except Exception as exc:
        return _wrap_result("reranked_search", t0, [], str(exc))


KNOWLEDGE_TOOLS = [
    semantic_search,
    keyword_search,
    bm25_search,
    hybrid_search,
    parent_document_search,
    sentence_window_search,
    multi_vector_search,
    reranked_search,
]

BUSINESS_READ_TOOLS = [
    get_customer_details,
    get_payment_history,
    get_payment_details,
    get_customer_refunds,
    get_refund_details,
    get_customer_tickets,
]

ALL_AGENTIC_TOOLS = KNOWLEDGE_TOOLS + BUSINESS_READ_TOOLS
TOOL_MAP = {t.name: t for t in ALL_AGENTIC_TOOLS}
