"""Self-RAG-inspired LangGraph (explicit grading & bounded feedback loops).

Note:
- Original Self-RAG fine-tunes a model to emit reflection tokens. This workflow
  approximates that reflection loop using explicit grading nodes & LangGraph edges.
"""

from __future__ import annotations

import time
from typing import Any, Callable

from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph

from langgraph_service.agentic_rag.edges import route_self_rag_after_eval
from langgraph_service.agentic_rag.nodes import (
    ABSTAIN_MSG,
    invoke_read_tool_safe,
    synthesize_grounded_answer,
)
from langgraph_service.agentic_rag.state import AgenticRAGState, initial_turn_state


def build_self_rag_graph(
    *,
    tool_fn: Callable[..., tuple[list[dict[str, Any]], dict[str, Any]]] | None = None,
    llm_fn: Callable[[str, str], tuple[str, dict[str, int] | None]] | None = None,
    grounding_fn: Callable[[str, list[dict[str, Any]]], dict[str, Any]] | None = None,
    answer_fn: Callable[[str, str], dict[str, Any]] | None = None,
):
    t_fn = tool_fn or invoke_read_tool_safe
    g_fn = grounding_fn or (
        lambda ans, evs: {
            "grounded": bool(evs) and "[" in ans,
            "explanation": "Deterministic citation presence check.",
        }
    )
    a_fn = answer_fn or (
        lambda q, ans: {
            "relevant": len(ans.strip()) >= 10,
            "complete": len(ans.strip()) >= 15,
            "score": 0.9 if len(ans.strip()) >= 15 else 0.4,
        }
    )

    def retrieve_node(state: AgenticRAGState) -> dict[str, Any]:
        attempt = int(state.get("retrieval_attempts", 0)) + 1
        strat = "hybrid_search" if attempt == 1 else "parent_document_search"
        evs, meta = t_fn(strat, query=state["original_query"])
        return {
            "evidence": evs,
            "tool_results": [meta],
            "selected_strategies": [strat],
            "retrieval_attempts": attempt,
            "execution_trace": [{"step": "retrieve", "attempt": attempt, "strategy": strat, "found": len(evs)}],
        }

    def generate_node(state: AgenticRAGState) -> dict[str, Any]:
        return synthesize_grounded_answer(state, llm_fn=llm_fn)

    def evaluate_node(state: AgenticRAGState) -> dict[str, Any]:
        grd = g_fn(state.get("final_answer", ""), state.get("evidence", []))
        ans = a_fn(state["original_query"], state.get("final_answer", ""))
        return {
            "grounding_grade": grd,
            "answer_grade": ans,
            "execution_trace": [{"step": "evaluate", "grounded": grd.get("grounded"), "complete": ans.get("complete")}],
        }

    def abstain_node(state: AgenticRAGState) -> dict[str, Any]:
        return {
            "final_answer": ABSTAIN_MSG,
            "messages": [AIMessage(content=ABSTAIN_MSG)],
            "status": "abstained",
            "execution_trace": [{"step": "abstain"}],
        }

    b = StateGraph(AgenticRAGState)
    b.add_node("retrieve", retrieve_node)
    b.add_node("generate", generate_node)
    b.add_node("evaluate", evaluate_node)
    b.add_node("abstain", abstain_node)

    b.add_edge(START, "retrieve")
    b.add_edge("retrieve", "generate")
    b.add_edge("generate", "evaluate")
    b.add_conditional_edges(
        "evaluate",
        route_self_rag_after_eval,
        {
            "accept": END,
            "regenerate": "generate",
            "retrieve_more": "retrieve",
            "abstain": "abstain",
        },
    )
    b.add_edge("abstain", END)
    return b.compile()


def run_self_rag_graph(query: str, **kwargs: Any) -> dict[str, Any]:
    t0 = time.perf_counter()
    out = build_self_rag_graph(**kwargs).invoke(
        initial_turn_state(query), config={"recursion_limit": 15}
    )
    return {
        "workflow": "langgraph_self_rag",
        "final_answer": out.get("final_answer", ""),
        "evidence": out.get("evidence", []),
        "grounding_grade": out.get("grounding_grade", {}),
        "answer_grade": out.get("answer_grade", {}),
        "retrieval_attempts": out.get("retrieval_attempts", 0),
        "generation_attempts": out.get("generation_attempts", 0),
        "status": "completed_verified" if out.get("status") != "abstained" else "abstained",
        "execution_trace": out.get("execution_trace", []),
        "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
    }
