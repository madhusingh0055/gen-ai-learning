"""Independently executable LangGraph fundamentals examples (offline-safe).

Run directly:
    python -m langgraph_service.examples
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from langgraph_service.basic_graph import build_basic_graph
from langgraph_service.conditional_graph import build_conditional_graph
from langgraph_service.reducers import (
    demo_add_messages_reducer,
    demo_parallel_conflict_without_reducer,
    demo_replacement_vs_reducer,
)
from langgraph_service.visualization import get_mermaid_diagram


async def demo_execution_modes() -> dict[str, Any]:
    """Demonstrate invoke, ainvoke, batch, abatch, stream (updates/values), astream."""
    graph = build_basic_graph()

    t0 = time.perf_counter()
    inv = graph.invoke({"message": "hello invoke"})
    inv_ms = round((time.perf_counter() - t0) * 1000, 3)

    ainv = await graph.ainvoke({"message": "hello ainvoke"})
    bat = graph.batch([{"message": "one"}, {"message": "two"}])
    abat = await graph.abatch([{"message": "three"}, {"message": "four"}])

    updates_events = list(graph.stream({"message": "stream updates"}, stream_mode="updates"))
    values_events = list(graph.stream({"message": "stream values"}, stream_mode="values"))
    astream_events = [ev async for ev in graph.astream({"message": "async stream"}, stream_mode="updates")]

    return {
        "invoke": inv,
        "invoke_ms": inv_ms,
        "ainvoke": ainv,
        "batch": bat,
        "abatch": abat,
        "stream_updates": updates_events,
        "stream_values": values_events,
        "astream_updates": astream_events,
    }


def demo_conditional_stream() -> list[dict[str, Any]]:
    graph = build_conditional_graph(use_llm=False)
    return list(
        graph.stream(
            {"message": "I want my money back for a duplicate charge", "execution_trace": [], "node_latencies_ms": {}, "errors": []},
            stream_mode="updates",
        )
    )


if __name__ == "__main__":
    print("=== Reducers: replacement vs. accumulation ===")
    print(demo_replacement_vs_reducer())
    print("\n=== Parallel conflict WITHOUT reducer ===")
    print(demo_parallel_conflict_without_reducer())
    print("\n=== add_messages reducer ===")
    print(demo_add_messages_reducer())
    print("\n=== Execution modes (invoke/ainvoke/batch/abatch/stream/astream) ===")
    print(asyncio.run(demo_execution_modes()))
    print("\n=== Conditional graph stream (updates) ===")
    print(demo_conditional_stream())
    print("\n=== Mermaid (conditional) ===")
    print(get_mermaid_diagram("conditional"))
