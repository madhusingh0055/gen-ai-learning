"""Sequential customer support workflow: START -> normalize -> classify -> generate -> validate -> END."""

from __future__ import annotations

import time
from typing import Any

from langgraph.graph import END, START, StateGraph

from langgraph_service.nodes import (
    classify_intent,
    generate_response,
    normalize_input,
    validate_response,
)
from langgraph_service.state import SupportState


def build_sequential_graph(*, use_llm: bool = True):
    """Compile the sequential support StateGraph."""
    builder = StateGraph(SupportState)
    builder.add_node("normalize", normalize_input)
    builder.add_node("classify", lambda s: classify_intent(s, use_llm=use_llm))
    builder.add_node("generate", lambda s: generate_response(s, use_llm=use_llm))
    builder.add_node("validate", validate_response)

    builder.add_edge(START, "normalize")
    builder.add_edge("normalize", "classify")
    builder.add_edge("classify", "generate")
    builder.add_edge("generate", "validate")
    builder.add_edge("validate", END)
    return builder.compile()


def run_sequential_graph(message: str, *, use_llm: bool = True) -> dict[str, Any]:
    """Run the sequential support workflow and return observable execution trace."""
    start = time.perf_counter()
    graph = build_sequential_graph(use_llm=use_llm)
    state = graph.invoke({"message": message, "execution_trace": [], "node_latencies_ms": {}, "errors": []})
    return {
        "response": state.get("response", ""),
        "intent": state.get("intent", "unknown"),
        "customer_id": state.get("customer_id"),
        "nodes_executed": state.get("execution_trace", []),
        "node_latencies_ms": state.get("node_latencies_ms", {}),
        "token_usage": state.get("token_usage"),
        "errors": state.get("errors", []),
        "execution_time_ms": round((time.perf_counter() - start) * 1000, 2),
        "status": state.get("status", "completed"),
    }
