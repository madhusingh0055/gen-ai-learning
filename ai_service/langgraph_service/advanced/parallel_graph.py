"""Static parallel execution with LangGraph supersteps & synchronization barrier.

Key concepts for learning:
- Supersteps:
  - LangGraph executes nodes with satisfied incoming edges together in one
    superstep. `START -> [classify, sentiment, summarize]` launches all 3 concurrently.
- Synchronization barrier:
  - `builder.add_edge(["classify", "sentiment", "summarize"], "combine")` waits
    until ALL THREE branches finish before running `combine`.
"""

from __future__ import annotations

import time
from operator import add
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from langgraph_service.advanced.error_handling import merge_dicts
from langgraph_service.nodes import _heuristic_intent


class ParallelAnalysisState(TypedDict, total=False):
    message: str
    intent: str
    sentiment: str
    summary: str
    combined: dict[str, Any]
    simulated_delay_ms: float
    node_latencies_ms: Annotated[dict[str, float], merge_dicts]
    execution_trace: Annotated[list[str], add]


def _detect_sentiment(text: str) -> str:
    low = text.lower()
    if any(w in low for w in ("angry", "terrible", "crash", "twice", "broken", "urgent", "fail", "cannot")):
        return "negative"
    if any(w in low for w in ("thank", "great", "awesome", "love", "resolved")):
        return "positive"
    return "neutral"


def _simple_summary(text: str) -> str:
    clean = " ".join(text.strip().split())
    return clean if len(clean) <= 100 else clean[:97] + "..."


def _maybe_sleep(state: ParallelAnalysisState) -> None:
    delay_ms = float(state.get("simulated_delay_ms", 0.0) or 0.0)
    if delay_ms > 0:
        time.sleep(delay_ms / 1000.0)


def _classify_node(state: ParallelAnalysisState) -> dict[str, Any]:
    t0 = time.perf_counter()
    _maybe_sleep(state)
    intent = _heuristic_intent(state["message"])
    return {
        "intent": intent,
        "node_latencies_ms": {"classify": round((time.perf_counter() - t0) * 1000, 2)},
        "execution_trace": ["classify"],
    }


def _sentiment_node(state: ParallelAnalysisState) -> dict[str, Any]:
    t0 = time.perf_counter()
    _maybe_sleep(state)
    sentiment = _detect_sentiment(state["message"])
    return {
        "sentiment": sentiment,
        "node_latencies_ms": {"sentiment": round((time.perf_counter() - t0) * 1000, 2)},
        "execution_trace": ["sentiment"],
    }


def _summarize_node(state: ParallelAnalysisState) -> dict[str, Any]:
    t0 = time.perf_counter()
    _maybe_sleep(state)
    summary = _simple_summary(state["message"])
    return {
        "summary": summary,
        "node_latencies_ms": {"summarize": round((time.perf_counter() - t0) * 1000, 2)},
        "execution_trace": ["summarize"],
    }


def _combine_node(state: ParallelAnalysisState) -> dict[str, Any]:
    t0 = time.perf_counter()
    combined = {
        "intent": state.get("intent"),
        "sentiment": state.get("sentiment"),
        "summary": state.get("summary"),
    }
    return {
        "combined": combined,
        "node_latencies_ms": {"combine": round((time.perf_counter() - t0) * 1000, 2)},
        "execution_trace": ["combine"],
    }


def build_parallel_graph():
    """Compile static parallel fan-out/barrier graph."""
    builder = StateGraph(ParallelAnalysisState)
    builder.add_node("classify", _classify_node)
    builder.add_node("sentiment", _sentiment_node)
    builder.add_node("summarize", _summarize_node)
    builder.add_node("combine", _combine_node)

    builder.add_edge(START, "classify")
    builder.add_edge(START, "sentiment")
    builder.add_edge(START, "summarize")
    builder.add_edge(["classify", "sentiment", "summarize"], "combine")
    builder.add_edge("combine", END)
    return builder.compile()


def build_sequential_analysis_graph():
    """Compile equivalent sequential graph for honest latency benchmarking."""
    builder = StateGraph(ParallelAnalysisState)
    builder.add_node("classify", _classify_node)
    builder.add_node("sentiment", _sentiment_node)
    builder.add_node("summarize", _summarize_node)
    builder.add_node("combine", _combine_node)

    builder.add_edge(START, "classify")
    builder.add_edge("classify", "sentiment")
    builder.add_edge("sentiment", "summarize")
    builder.add_edge("summarize", "combine")
    builder.add_edge("combine", END)
    return builder.compile()


def run_parallel_graph(message: str, *, simulated_delay_ms: float = 0.0) -> dict[str, Any]:
    clean = message.strip()
    if not clean:
        raise ValueError("message cannot be empty.")
    t0 = time.perf_counter()
    out = build_parallel_graph().invoke(
        {
            "message": clean,
            "simulated_delay_ms": simulated_delay_ms,
            "node_latencies_ms": {},
            "execution_trace": [],
        }
    )
    return {
        "workflow": "static_parallel",
        "message": clean,
        "result": out.get("combined", {}),
        "node_latencies_ms": out.get("node_latencies_ms", {}),
        "nodes_executed": out.get("execution_trace", []),
        "execution_time_ms": round((time.perf_counter() - t0) * 1000, 2),
        "simulated_delay_ms": simulated_delay_ms,
        "status": "completed",
    }


def benchmark_sequential_vs_parallel(message: str, *, simulated_delay_ms: float = 40.0) -> dict[str, Any]:
    """Measure real wall-clock execution time of compiled sequential vs. parallel graphs."""
    init = {
        "message": message.strip(),
        "simulated_delay_ms": simulated_delay_ms,
        "node_latencies_ms": {},
        "execution_trace": [],
    }
    seq_graph = build_sequential_analysis_graph()
    par_graph = build_parallel_graph()

    t_seq = time.perf_counter()
    seq_out = seq_graph.invoke(init)
    seq_ms = round((time.perf_counter() - t_seq) * 1000, 2)

    t_par = time.perf_counter()
    par_out = par_graph.invoke(init)
    par_ms = round((time.perf_counter() - t_par) * 1000, 2)

    return {
        "message": message.strip(),
        "simulated_delay_ms_per_node": simulated_delay_ms,
        "sequential_ms": seq_ms,
        "parallel_ms": par_ms,
        "speedup_ratio": round(seq_ms / max(0.01, par_ms), 2),
        "sequential_result": seq_out.get("combined"),
        "parallel_result": par_out.get("combined"),
        "note": (
            "Measured wall-clock invoke() times (graph compile excluded) using simulated "
            "per-node sleep when simulated_delay_ms > 0; pass 0.0 for pure graph overhead."
        ),
    }
