"""Dynamic parallelism using LangGraph `Send` for decomposed subquestions.

Key concepts for learning:
- Static vs. dynamic parallelism:
  - Static (`add_edge(START, "a")`, `add_edge(START, "b")`): branch count is fixed at compile time.
  - Dynamic (`Send("worker", payload)`): runtime determines how many parallel workers spawn
    based on the query (e.g., 2 subquestions vs. 5 subquestions).
- Safety caps:
  - Empty subquestion lists skip workers gracefully instead of crashing.
  - Hard cap of `MAX_WORKERS = 5` prevents unbounded parallel fan-out.
"""

from __future__ import annotations

import time
from operator import add
from typing import Annotated, Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from langgraph_service.advanced.error_handling import (
    make_error_record,
    merge_by_worker_id,
    merge_documents,
    merge_errors,
)
from rag_service.query_transformation.decomposition import decompose_query
from rag_service.retriever import retrieve_documents

MAX_DYNAMIC_WORKERS = 5


class DynamicState(TypedDict, total=False):
    query: str
    backend: str
    subquestions: list[dict[str, str]]
    worker_results: Annotated[dict[str, dict[str, Any]], merge_by_worker_id]
    documents: Annotated[list[dict[str, Any]], merge_documents]
    answer: str
    degraded: bool
    status: str
    errors: Annotated[list[dict[str, Any]], merge_errors]
    execution_trace: Annotated[list[str], add]


class SubquestionPayload(TypedDict):
    subquestion_id: str
    question: str
    backend: str


def build_dynamic_parallel_graph(
    *,
    decompose_fn: Callable[[str], list[str]] | None = None,
    retrieve_fn: Callable[[str, str], list[dict[str, Any]]] | None = None,
):
    """Compile dynamic Send-based subquestion retrieval workflow."""

    def decompose_node(state: DynamicState) -> dict[str, Any]:
        fn = decompose_fn or (lambda q: decompose_query(q, max_subquestions=MAX_DYNAMIC_WORKERS))
        try:
            raw_qs = fn(state["query"])
        except Exception as exc:
            return {
                "subquestions": [],
                "errors": [make_error_record(component="decompose", error_type=type(exc).__name__, message=str(exc), recoverable=True)],
                "execution_trace": ["decompose_failed"],
            }
        cleaned = [q.strip() for q in raw_qs if str(q).strip()][:MAX_DYNAMIC_WORKERS]
        items = [{"subquestion_id": f"SQ{idx:02d}", "question": q} for idx, q in enumerate(cleaned, start=1)]
        return {"subquestions": items, "execution_trace": [f"decompose(n={len(items)})"]}

    def distribute_questions(state: DynamicState) -> list[Send] | str:
        subs = state.get("subquestions", [])
        if not subs:
            return "consolidate"
        return [
            Send(
                "retrieve_subquestion",
                {
                    "subquestion_id": item["subquestion_id"],
                    "question": item["question"],
                    "backend": state.get("backend", "qdrant"),
                },
            )
            for item in subs[:MAX_DYNAMIC_WORKERS]
        ]

    def retrieve_subquestion(payload: SubquestionPayload) -> dict[str, Any]:
        sq_id = payload["subquestion_id"]
        question = payload["question"]
        fn = retrieve_fn or (lambda q, b: retrieve_documents(q, top_k=3, backend=b))
        try:
            docs = fn(question, payload.get("backend", "qdrant"))
            return {
                "worker_results": {
                    sq_id: {
                        "subquestion_id": sq_id,
                        "question": question,
                        "status": "ok",
                        "docs_count": len(docs),
                        "document_ids": [d.get("document_id") for d in docs],
                    }
                },
                "documents": docs,
                "execution_trace": [f"worker:{sq_id}(n={len(docs)})"],
            }
        except Exception as exc:
            return {
                "worker_results": {
                    sq_id: {"subquestion_id": sq_id, "question": question, "status": "error", "error": str(exc)}
                },
                "errors": [make_error_record(component="retrieve_subquestion", error_type=type(exc).__name__, message=str(exc), recoverable=True, worker_id=sq_id)],
                "execution_trace": [f"worker:{sq_id}_failed"],
            }

    def consolidate_node(state: DynamicState) -> dict[str, Any]:
        workers = state.get("worker_results", {})
        docs = state.get("documents", [])
        degraded = bool(state.get("errors"))
        if not workers:
            return {
                "answer": "No subquestions were generated to investigate.",
                "degraded": degraded,
                "status": "empty_subquestions",
                "execution_trace": ["consolidate_empty"],
            }
        lines = [
            f"- {wid}: {w['question']} -> {w.get('document_ids', w.get('error'))}"
            for wid, w in workers.items()
        ]
        ans = f"Investigated {len(workers)} subquestion(s) across {len(docs)} unique document(s):\n" + "\n".join(lines)
        return {
            "answer": ans,
            "degraded": degraded,
            "status": "degraded" if degraded else "completed",
            "execution_trace": ["consolidate"],
        }

    builder = StateGraph(DynamicState)
    builder.add_node("decompose", decompose_node)
    builder.add_node("retrieve_subquestion", retrieve_subquestion)
    builder.add_node("consolidate", consolidate_node)
    builder.add_edge(START, "decompose")
    builder.add_conditional_edges("decompose", distribute_questions, ["retrieve_subquestion", "consolidate"])
    builder.add_edge("retrieve_subquestion", "consolidate")
    builder.add_edge("consolidate", END)
    return builder.compile()


def run_dynamic_parallel(
    query: str,
    *,
    backend: str = "qdrant",
    subquestions: list[str] | None = None,
    retrieve_fn: Callable[[str, str], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    clean = query.strip()
    if not clean:
        raise ValueError("query cannot be empty.")
    t0 = time.perf_counter()
    d_fn = (lambda _q: subquestions) if subquestions is not None else None
    out = build_dynamic_parallel_graph(decompose_fn=d_fn, retrieve_fn=retrieve_fn).invoke(
        {
            "query": clean,
            "backend": backend,
            "worker_results": {},
            "documents": [],
            "errors": [],
            "execution_trace": [],
        }
    )
    return {
        "workflow": "dynamic_parallel_send",
        "query": clean,
        "subquestions": out.get("subquestions", []),
        "worker_results": out.get("worker_results", {}),
        "documents": out.get("documents", []),
        "answer": out.get("answer", ""),
        "degraded": bool(out.get("degraded", False)),
        "errors": out.get("errors", []),
        "status": out.get("status", "completed"),
        "execution_trace": out.get("execution_trace", []),
        "execution_time_ms": round((time.perf_counter() - t0) * 1000, 2),
    }
