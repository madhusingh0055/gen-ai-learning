"""Independently executable examples for Advanced LangGraph Orchestration.

Run directly:
    python -m langgraph_service.advanced.examples
"""

from __future__ import annotations

from langgraph_service.advanced.command_graph import run_command_graph
from langgraph_service.advanced.error_handling import merge_documents, merge_token_usage
from langgraph_service.advanced.map_reduce import compare_sequential_vs_map_reduce
from langgraph_service.advanced.parallel_graph import benchmark_sequential_vs_parallel
from langgraph_service.advanced.retry_policy import (
    demo_recursion_limit,
    demo_retry_policy_behavior,
)


def demo_deterministic_reducers() -> dict:
    a = [{"chunk_id": "C1", "score": 0.6, "retriever": "bm25"}, {"chunk_id": "C2", "score": 0.8, "retriever": "bm25"}]
    b = [{"chunk_id": "C1", "score": 0.9, "retriever": "dense"}]
    merged_ab = merge_documents(a, b)
    merged_ba = merge_documents(b, a)
    assert [d["chunk_id"] for d in merged_ab] == [d["chunk_id"] for d in merged_ba]
    assert merged_ab[0]["retrievers"] == ["bm25", "dense"]
    tokens = merge_token_usage({"prompt_tokens": 10, "completion_tokens": 5}, {"prompt_tokens": 20, "completion_tokens": 7})
    return {"order_independent": True, "merged_docs": merged_ab, "merged_tokens": tokens}


if __name__ == "__main__":
    print("Deterministic Reducers:", demo_deterministic_reducers())
    print("RetryPolicy (transient):", demo_retry_policy_behavior(fail_times=2, permanent=False))
    print("RetryPolicy (permanent):", demo_retry_policy_behavior(fail_times=2, permanent=True))
    print("Recursion Limit:", demo_recursion_limit(recursion_limit=8))
    print("Command Routing:", run_command_graph("I need a refund for duplicate charge"))
    print("Parallel Benchmark:", benchmark_sequential_vs_parallel("My app keeps crashing!", simulated_delay_ms=25.0))
    sample_doc = " ".join(["CloudDesk supports refunds for duplicate charges within 30 days."] * 25)
    print("MapReduce Benchmark:", compare_sequential_vs_map_reduce(sample_doc, chunk_size=250, simulated_delay_ms=15.0))
