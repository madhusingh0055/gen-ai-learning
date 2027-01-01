"""Intent-based conditional routing workflow using LangGraph conditional edges.

Flow:
START -> normalize -> classify -> (conditional edge via route_intent)
      -> billing_support | refund_support | technical_support | account_support
         | general_support | clarification_support
      -> END
"""

from __future__ import annotations

import time
from typing import Any

from langgraph.graph import END, START, StateGraph

from langgraph_service.edges import INTENT_ROUTE_MAP, route_intent
from langgraph_service.nodes import (
    classify_intent,
    make_specialized_support_node,
    normalize_input,
)
from langgraph_service.state import SupportState


def build_conditional_graph(*, use_llm: bool = True):
    """Compile the intent-routing conditional support graph."""
    builder = StateGraph(SupportState)
    builder.add_node("normalize", normalize_input)
    builder.add_node("classify", lambda s: classify_intent(s, use_llm=use_llm))

    for node_name in sorted(set(INTENT_ROUTE_MAP.values())):
        builder.add_node(node_name, make_specialized_support_node(node_name))
        builder.add_edge(node_name, END)

    builder.add_edge(START, "normalize")
    builder.add_edge("normalize", "classify")
    builder.add_conditional_edges("classify", route_intent, INTENT_ROUTE_MAP)
    return builder.compile()


def run_conditional_graph(message: str, *, use_llm: bool = True) -> dict[str, Any]:
    """Execute the conditional routing graph and report the selected branch."""
    start = time.perf_counter()
    graph = build_conditional_graph(use_llm=use_llm)
    state = graph.invoke({"message": message, "execution_trace": [], "node_latencies_ms": {}, "errors": []})
    return {
        "response": state.get("response", ""),
        "intent": state.get("intent", "unknown"),
        "selected_node": state.get("selected_node"),
        "customer_id": state.get("customer_id"),
        "nodes_executed": state.get("execution_trace", []),
        "node_latencies_ms": state.get("node_latencies_ms", {}),
        "errors": state.get("errors", []),
        "execution_time_ms": round((time.perf_counter() - start) * 1000, 2),
        "status": state.get("status", "completed"),
    }
