"""Graph-based Adaptive RAG converted to LangGraph."""

from __future__ import annotations

import time
from typing import Any, Callable

from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph

from langgraph_service.agentic_rag.edges import route_adaptive
from langgraph_service.agentic_rag.nodes import (
    CLARIFICATION_MSG,
    OUT_OF_SCOPE_MSG,
    invoke_read_tool_safe,
    synthesize_grounded_answer,
)
from langgraph_service.agentic_rag.router import deterministic_strategy_route
from langgraph_service.agentic_rag.state import AgenticRAGState, initial_turn_state


def build_adaptive_rag_graph(
    *,
    route_fn: Callable[..., dict[str, Any]] | None = None,
    tool_fn: Callable[..., tuple[list[dict[str, Any]], dict[str, Any]]] | None = None,
    llm_fn: Callable[[str, str], tuple[str, dict[str, int] | None]] | None = None,
):
    r_fn = route_fn or (lambda q, cid: deterministic_strategy_route(q, customer_id=cid))
    t_fn = tool_fn or invoke_read_tool_safe

    def analyze_and_route(state: AgenticRAGState) -> dict[str, Any]:
        dec = r_fn(state["original_query"], state.get("customer_id"))
        return {
            "route": dec["route"],
            "selected_strategies": [dec["selected_strategy"]],
            "execution_trace": [{"step": "route", "route": dec["route"], "strategy": dec["selected_strategy"]}],
        }

    def direct_node(state: AgenticRAGState) -> dict[str, Any]:
        ans = "Hello! I am the CloudDesk support assistant. How can I help you today?"
        return {"final_answer": ans, "messages": [AIMessage(content=ans)], "status": "completed_direct", "execution_trace": [{"step": "direct_response"}]}

    def clarify_node(state: AgenticRAGState) -> dict[str, Any]:
        return {"final_answer": CLARIFICATION_MSG, "messages": [AIMessage(content=CLARIFICATION_MSG)], "status": "needs_clarification", "execution_trace": [{"step": "clarification"}]}

    def oos_node(state: AgenticRAGState) -> dict[str, Any]:
        return {"final_answer": OUT_OF_SCOPE_MSG, "messages": [AIMessage(content=OUT_OF_SCOPE_MSG)], "status": "out_of_scope", "execution_trace": [{"step": "out_of_scope"}]}

    def execute_retrieval(state: AgenticRAGState) -> dict[str, Any]:
        route = state.get("route", "basic_rag")
        strat = (state.get("selected_strategies") or ["hybrid_search"])[-1]
        evs: list[dict[str, Any]] = []
        tr: list[dict[str, Any]] = []
        if route in ("business_api", "combined") and state.get("customer_id"):
            biz_ev, biz_meta = t_fn("get_payment_history", arguments={"customer_id": state["customer_id"]})
            evs.extend(biz_ev)
            tr.append(biz_meta)
        if route in ("basic_rag", "advanced_rag", "combined"):
            k_ev, k_meta = t_fn(strat, query=state["original_query"])
            evs.extend(k_ev)
            tr.append(k_meta)
        return {
            "evidence": evs,
            "tool_results": tr,
            "retrieval_attempts": 1,
            "execution_trace": [{"step": "retrieve", "route": route, "evidence_found": len(evs)}],
        }

    def generate_node(state: AgenticRAGState) -> dict[str, Any]:
        return synthesize_grounded_answer(state, llm_fn=llm_fn)

    b = StateGraph(AgenticRAGState)
    b.add_node("analyze", analyze_and_route)
    b.add_node("direct_response", direct_node)
    b.add_node("clarification", clarify_node)
    b.add_node("out_of_scope", oos_node)
    b.add_node("execute_strategy", execute_retrieval)
    b.add_node("generate", generate_node)

    b.add_edge(START, "analyze")
    b.add_conditional_edges(
        "analyze",
        route_adaptive,
        {
            "direct_response": "direct_response",
            "clarification": "clarification",
            "out_of_scope": "out_of_scope",
            "basic_rag": "execute_strategy",
            "advanced_rag": "execute_strategy",
            "business_api": "execute_strategy",
            "combined": "execute_strategy",
        },
    )
    b.add_edge("direct_response", END)
    b.add_edge("clarification", END)
    b.add_edge("out_of_scope", END)
    b.add_edge("execute_strategy", "generate")
    b.add_edge("generate", END)
    return b.compile()


def run_adaptive_graph(query: str, *, customer_id: str | None = None, **kwargs: Any) -> dict[str, Any]:
    t0 = time.perf_counter()
    out = build_adaptive_rag_graph(**kwargs).invoke(initial_turn_state(query, customer_id=customer_id))
    return {
        "workflow": "langgraph_adaptive_rag",
        "route": out.get("route"),
        "final_answer": out.get("final_answer", ""),
        "evidence": out.get("evidence", []),
        "selected_strategies": out.get("selected_strategies", []),
        "tool_results": out.get("tool_results", []),
        "status": out.get("status"),
        "execution_trace": out.get("execution_trace", []),
        "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
    }
