"""Fan-out / Fan-in multi-retriever graph (BM25 + Dense + Parent-Child -> RRF -> Answer).

Key concepts for learning:
- Independent parallel retrieval vs. dependent tasks:
  - BM25, Dense, and Parent-Child all only depend on `query`, so they fan out
    simultaneously in one superstep.
  - Fusion (RRF), deduplication, and answer generation depend on ALL surviving
    retrievers finishing, so they sit behind the fan-in barrier.
- Fault tolerance:
  - If one retriever raises an error, the node catches it, appends to `errors`,
    and sets degraded status instead of silently disappearing or crashing the graph!
"""

from __future__ import annotations

import time
from operator import add
from typing import Annotated, Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from langgraph_service.advanced.error_handling import (
    make_error_record,
    merge_dicts,
    merge_documents,
    merge_errors,
)
from rag_service.advanced_indexing.parent_child import parent_child_search
from rag_service.context_builder import build_context
from rag_service.generator import generate_answer
from rag_service.retriever import retrieve_documents
from rag_service.sparse_retrieval.retriever import search_bm25


class FanOutState(TypedDict, total=False):
    query: str
    top_k: int
    backend: str
    documents: Annotated[list[dict[str, Any]], merge_documents]
    retriever_lists: Annotated[dict[str, list[dict[str, Any]]], merge_dicts]
    fused_documents: list[dict[str, Any]]
    answer: str
    degraded: bool
    status: str
    errors: Annotated[list[dict[str, Any]], merge_errors]
    execution_trace: Annotated[list[str], add]
    node_latencies_ms: Annotated[dict[str, float], merge_dicts]


def build_fan_out_graph(
    *,
    bm25_fn: Callable[[str, int], list[dict[str, Any]]] | None = None,
    dense_fn: Callable[[str, int, str], list[dict[str, Any]]] | None = None,
    parent_child_fn: Callable[[str, int, str], list[dict[str, Any]]] | None = None,
    generate_fn: Callable[[str, str], tuple[str, dict[str, Any]]] | None = None,
):
    """Compile BM25 + Dense + Parent-Child fan-out / RRF fan-in workflow."""

    def _run_retriever(name: str, fn: Callable[[], list[dict[str, Any]]]) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            raw = fn()
            tagged = [{**d, "retriever": name, "retrievers": [name]} for d in raw]
            return {
                "documents": tagged,
                "retriever_lists": {name: tagged},
                "execution_trace": [f"retrieve_{name}(n={len(tagged)})"],
                "node_latencies_ms": {f"retrieve_{name}": round((time.perf_counter() - t0) * 1000, 2)},
            }
        except Exception as exc:
            err = make_error_record(
                component=f"retrieve_{name}",
                error_type=type(exc).__name__,
                message=str(exc),
                recoverable=True,
                worker_id=name,
            )
            return {
                "errors": [err],
                "retriever_lists": {name: []},
                "execution_trace": [f"retrieve_{name}_failed"],
                "node_latencies_ms": {f"retrieve_{name}": round((time.perf_counter() - t0) * 1000, 2)},
            }

    def bm25_node(state: FanOutState) -> dict[str, Any]:
        k = int(state.get("top_k", 5))
        fn = bm25_fn or (lambda q, top_k: search_bm25(q, top_k=top_k).get("results", []))
        return _run_retriever("bm25", lambda: fn(state["query"], k))

    def dense_node(state: FanOutState) -> dict[str, Any]:
        k = int(state.get("top_k", 5))
        b = state.get("backend", "qdrant")
        fn = dense_fn or (lambda q, top_k, backend: retrieve_documents(q, top_k=top_k, backend=backend))
        return _run_retriever("dense", lambda: fn(state["query"], k, b))

    def pc_node(state: FanOutState) -> dict[str, Any]:
        k = int(state.get("top_k", 5))
        b = state.get("backend", "qdrant")
        fn = parent_child_fn or (lambda q, top_k, backend: parent_child_search(q, top_k=top_k, backend=backend).get("results", []))
        return _run_retriever("parent_child", lambda: fn(state["query"], k, b))

    def fuse_and_answer_node(state: FanOutState) -> dict[str, Any]:
        t0 = time.perf_counter()
        rrf_k = 60
        scores: dict[str, float] = {}
        doc_map: dict[str, dict[str, Any]] = {}
        origin: dict[str, set[str]] = {}

        for ret_name, items in (state.get("retriever_lists") or {}).items():
            for rank, item in enumerate(items, start=1):
                key = str(item.get("chunk_id") or item.get("document_id") or "")
                if not key:
                    continue
                scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
                origin.setdefault(key, set()).add(ret_name)
                if key not in doc_map:
                    doc_map[key] = item

        ranked_keys = sorted(scores.keys(), key=lambda k: (-scores[k], k))[: int(state.get("top_k", 5))]
        fused: list[dict[str, Any]] = []
        for rank, key in enumerate(ranked_keys, start=1):
            fused.append(
                {
                    **doc_map[key],
                    "rank": rank,
                    "rrf_score": round(scores[key], 6),
                    "retrievers": sorted(origin[key]),
                }
            )

        degraded = bool(state.get("errors"))
        if not fused:
            return {
                "fused_documents": [],
                "answer": "No verified documents could be retrieved from the available retrievers.",
                "degraded": True,
                "status": "degraded_empty" if degraded else "no_results",
                "execution_trace": ["fan_in_rrf_empty"],
                "node_latencies_ms": {"fan_in": round((time.perf_counter() - t0) * 1000, 2)},
            }

        ctx, _ = build_context(fused, max_chars=4000)
        g_fn = generate_fn or generate_answer
        try:
            ans, _ = g_fn(state["query"], ctx)
            status = "degraded" if degraded else "completed"
        except Exception as exc:
            ans = f"Retrieved {len(fused)} relevant document(s), but answer generation failed: {exc}"
            status = "degraded"
            return {
                "fused_documents": fused,
                "answer": ans,
                "degraded": True,
                "status": status,
                "errors": [make_error_record(component="generate_answer", error_type=type(exc).__name__, message=str(exc), recoverable=True)],
                "execution_trace": ["fan_in_rrf_gen_failed"],
                "node_latencies_ms": {"fan_in": round((time.perf_counter() - t0) * 1000, 2)},
            }

        return {
            "fused_documents": fused,
            "answer": ans,
            "degraded": degraded,
            "status": status,
            "execution_trace": [f"fan_in_rrf(fused={len(fused)})"],
            "node_latencies_ms": {"fan_in": round((time.perf_counter() - t0) * 1000, 2)},
        }

    builder = StateGraph(FanOutState)
    builder.add_node("retrieve_bm25", bm25_node)
    builder.add_node("retrieve_dense", dense_node)
    builder.add_node("retrieve_parent_child", pc_node)
    builder.add_node("fan_in", fuse_and_answer_node)

    builder.add_edge(START, "retrieve_bm25")
    builder.add_edge(START, "retrieve_dense")
    builder.add_edge(START, "retrieve_parent_child")
    builder.add_edge(["retrieve_bm25", "retrieve_dense", "retrieve_parent_child"], "fan_in")
    builder.add_edge("fan_in", END)
    return builder.compile()


def run_fan_out_graph(query: str, *, top_k: int = 5, backend: str = "qdrant") -> dict[str, Any]:
    clean = query.strip()
    if not clean:
        raise ValueError("query cannot be empty.")
    t0 = time.perf_counter()
    out = build_fan_out_graph().invoke(
        {
            "query": clean,
            "top_k": top_k,
            "backend": backend,
            "documents": [],
            "retriever_lists": {},
            "errors": [],
            "execution_trace": [],
            "node_latencies_ms": {},
        }
    )
    return {
        "workflow": "fan_out_fan_in",
        "query": clean,
        "answer": out.get("answer", ""),
        "documents": out.get("fused_documents", []),
        "degraded": bool(out.get("degraded", False)),
        "errors": out.get("errors", []),
        "nodes_executed": out.get("execution_trace", []),
        "node_latencies_ms": out.get("node_latencies_ms", {}),
        "status": out.get("status", "completed"),
        "execution_time_ms": round((time.perf_counter() - t0) * 1000, 2),
    }
