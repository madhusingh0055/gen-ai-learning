"""Sequential LangGraph conversion of Basic RAG.

Flow:
START -> retrieve -> build_context -> generate -> validate_citations -> END

Kept intentionally sequential (no autonomous retry loops yet) so you can
compare the exact same pipeline side-by-side against native `rag_pipeline()`.
"""

from __future__ import annotations

import time
from typing import Any, Callable

from langgraph.graph import END, START, StateGraph

from langgraph_service.state import RAGGraphState
from rag_service.context_builder import build_context
from rag_service.generator import generate_answer
from rag_service.pipeline import INSUFFICIENT_CONTEXT_ANSWER, extract_citations, rag_pipeline, validate_citations
from rag_service.retriever import retrieve_documents


def build_rag_graph(
    *,
    retrieve_fn: Callable[..., list[dict[str, Any]]] | None = None,
    generate_fn: Callable[[str, str], tuple[str, dict[str, Any]]] | None = None,
):
    """Compile the sequential Basic RAG LangGraph."""
    r_fn = retrieve_fn or retrieve_documents
    g_fn = generate_fn or generate_answer

    def retrieve_node(state: RAGGraphState) -> dict[str, Any]:
        start = time.perf_counter()
        docs = r_fn(
            state["query"],
            top_k=int(state.get("top_k", 3)),
            backend=state.get("backend", "qdrant"),
        )
        return {
            "documents": docs,
            "execution_trace": ["retrieve"],
            "node_latencies_ms": {"retrieve": round((time.perf_counter() - start) * 1000, 2)},
        }

    def context_node(state: RAGGraphState) -> dict[str, Any]:
        start = time.perf_counter()
        ctx, included = build_context(state.get("documents", []), max_chars=3000)
        return {
            "context": ctx,
            "included_documents": included,
            "execution_trace": ["build_context"],
            "node_latencies_ms": {"build_context": round((time.perf_counter() - start) * 1000, 2)},
        }

    def generate_node(state: RAGGraphState) -> dict[str, Any]:
        start = time.perf_counter()
        included = state.get("included_documents", [])
        if not included:
            return {
                "answer": INSUFFICIENT_CONTEXT_ANSWER,
                "token_usage": None,
                "execution_trace": ["generate_abstained"],
                "node_latencies_ms": {"generate": round((time.perf_counter() - start) * 1000, 2)},
            }
        answer, meta = g_fn(state["query"], state.get("context", ""))
        return {
            "answer": answer,
            "token_usage": meta.get("token_usage"),
            "execution_trace": ["generate"],
            "node_latencies_ms": {"generate": round((time.perf_counter() - start) * 1000, 2)},
        }

    def validate_node(state: RAGGraphState) -> dict[str, Any]:
        start = time.perf_counter()
        answer = state.get("answer", "")
        included = state.get("included_documents", [])
        validation = validate_citations(answer, included)
        return {
            "citations": extract_citations(answer),
            "validation": validation,
            "status": "completed",
            "execution_trace": ["validate_citations"],
            "node_latencies_ms": {"validate_citations": round((time.perf_counter() - start) * 1000, 2)},
        }

    builder = StateGraph(RAGGraphState)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("build_context", context_node)
    builder.add_node("generate", generate_node)
    builder.add_node("validate_citations", validate_node)

    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "build_context")
    builder.add_edge("build_context", "generate")
    builder.add_edge("generate", "validate_citations")
    builder.add_edge("validate_citations", END)
    return builder.compile()


def run_rag_graph(
    query: str,
    *,
    top_k: int = 3,
    backend: str = "qdrant",
    retrieve_fn: Callable[..., list[dict[str, Any]]] | None = None,
    generate_fn: Callable[[str, str], tuple[str, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Execute the LangGraph Basic RAG workflow."""
    clean = query.strip()
    if not clean:
        raise ValueError("query cannot be empty.")

    start = time.perf_counter()
    graph = build_rag_graph(retrieve_fn=retrieve_fn, generate_fn=generate_fn)
    state = graph.invoke(
        {
            "query": clean,
            "top_k": top_k,
            "backend": backend,
            "execution_trace": [],
            "node_latencies_ms": {},
        }
    )
    return {
        "query": clean,
        "answer": state.get("answer", ""),
        "sources": state.get("included_documents", []),
        "citations": state.get("citations", []),
        "validation": state.get("validation", {}),
        "nodes_executed": state.get("execution_trace", []),
        "node_latencies_ms": state.get("node_latencies_ms", {}),
        "token_usage": state.get("token_usage"),
        "execution_time_ms": round((time.perf_counter() - start) * 1000, 2),
        "status": state.get("status", "completed"),
    }


def compare_native_vs_langgraph_rag(
    query: str,
    *,
    top_k: int = 3,
    backend: str = "qdrant",
) -> dict[str, Any]:
    """Execute both native Python RAG and LangGraph RAG and compare latency & output."""
    n_start = time.perf_counter()
    native_res = rag_pipeline(query, top_k=top_k, backend=backend)
    native_ms = round((time.perf_counter() - n_start) * 1000, 2)

    lg_res = run_rag_graph(query, top_k=top_k, backend=backend)
    return {
        "query": query.strip(),
        "backend": backend,
        "native_python": {
            "answer": native_res.get("answer"),
            "sources_count": len(native_res.get("sources", [])),
            "execution_time_ms": native_ms,
            "token_usage": native_res.get("token_usage"),
        },
        "langgraph": {
            "answer": lg_res.get("answer"),
            "sources_count": len(lg_res.get("sources", [])),
            "nodes_executed": lg_res.get("nodes_executed", []),
            "node_latencies_ms": lg_res.get("node_latencies_ms", {}),
            "execution_time_ms": lg_res.get("execution_time_ms"),
            "token_usage": lg_res.get("token_usage"),
        },
        "orchestration_note": (
            "Both call the same retriever, context builder, generator, and citation validator; "
            "LangGraph adds explicit typed state, node-level timing, streaming, and Mermaid visualization."
        ),
    }
