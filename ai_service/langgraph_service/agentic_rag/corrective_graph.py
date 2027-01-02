"""Graph-based Corrective RAG (CRAG-inspired) using LangGraph cycles."""

from __future__ import annotations

import time
from typing import Any, Callable

from langgraph.graph import END, START, StateGraph

from langgraph_service.agentic_rag.edges import route_corrective
from langgraph_service.agentic_rag.nodes import (
    choose_correction_strategy,
    invoke_read_tool_safe,
    synthesize_grounded_answer,
)
from langgraph_service.agentic_rag.state import AgenticRAGState, initial_turn_state


def build_corrective_rag_graph(
    *,
    tool_fn: Callable[..., tuple[list[dict[str, Any]], dict[str, Any]]] | None = None,
    grade_evidence_fn: Callable[[str, list[dict[str, Any]]], dict[str, Any]] | None = None,
    rewrite_fn: Callable[[str], str] | None = None,
    llm_fn: Callable[[str, str], tuple[str, dict[str, int] | None]] | None = None,
):
    t_fn = tool_fn or invoke_read_tool_safe
    ev_fn = grade_evidence_fn or (
        lambda q, evs: {
            "sufficient": any(float(e.get("relevance_score", 0.0)) >= 0.5 for e in evs),
            "reason": "Heuristic score check" if evs else "No evidence retrieved",
        }
    )
    rw_fn = rewrite_fn or (lambda q: f"CloudDesk policy {q}")

    def retrieve_node(state: AgenticRAGState) -> dict[str, Any]:
        attempt = int(state.get("retrieval_attempts", 0)) + 1
        q = state.get("current_query", state["original_query"])
        strat = "semantic_search" if attempt == 1 else choose_correction_strategy(q, state.get("attempted_calls", []))
        sig = f"{strat}:{q.strip().lower()}"
        evs, meta = t_fn(strat, query=q)
        return {
            "evidence": evs,
            "tool_results": [meta],
            "selected_strategies": [strat],
            "attempted_calls": [sig],
            "retrieval_attempts": attempt,
            "execution_trace": [{"step": "retrieve", "attempt": attempt, "strategy": strat, "found": len(evs)}],
        }

    def grade_node(state: AgenticRAGState) -> dict[str, Any]:
        grade = ev_fn(state["original_query"], state.get("evidence", []))
        return {
            "evidence_grade": grade,
            "execution_trace": [{"step": "grade_evidence", "sufficient": bool(grade.get("sufficient"))}],
        }

    def rewrite_node(state: AgenticRAGState) -> dict[str, Any]:
        new_q = rw_fn(state["original_query"])
        return {
            "current_query": new_q,
            "execution_trace": [{"step": "rewrite_query", "new_query": new_q}],
        }

    def generate_node(state: AgenticRAGState) -> dict[str, Any]:
        return synthesize_grounded_answer(state, llm_fn=llm_fn)

    b = StateGraph(AgenticRAGState)
    b.add_node("retrieve", retrieve_node)
    b.add_node("grade_evidence", grade_node)
    b.add_node("correct", rewrite_node)
    b.add_node("generate", generate_node)

    b.add_edge(START, "retrieve")
    b.add_edge("retrieve", "grade_evidence")
    b.add_conditional_edges("grade_evidence", route_corrective, {"generate": "generate", "correct": "correct"})
    b.add_edge("correct", "retrieve")
    b.add_edge("generate", END)
    return b.compile()


def run_corrective_graph(query: str, **kwargs: Any) -> dict[str, Any]:
    t0 = time.perf_counter()
    out = build_corrective_rag_graph(**kwargs).invoke(
        initial_turn_state(query), config={"recursion_limit": 15}
    )
    return {
        "workflow": "langgraph_corrective_rag",
        "final_answer": out.get("final_answer", ""),
        "evidence": out.get("evidence", []),
        "evidence_grade": out.get("evidence_grade", {}),
        "selected_strategies": out.get("selected_strategies", []),
        "retrieval_attempts": out.get("retrieval_attempts", 0),
        "status": out.get("status"),
        "execution_trace": out.get("execution_trace", []),
        "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
    }
