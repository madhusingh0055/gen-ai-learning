"""Advanced LangGraph orchestration patterns package."""

from langgraph_service.advanced.command_graph import build_command_graph, run_command_graph
from langgraph_service.advanced.cyclic_graph import build_cyclic_graph, run_cyclic_graph
from langgraph_service.advanced.dynamic_parallel import build_dynamic_parallel_graph, run_dynamic_parallel
from langgraph_service.advanced.fan_out_fan_in import build_fan_out_graph, run_fan_out_graph
from langgraph_service.advanced.map_reduce import (
    build_map_reduce_graph,
    compare_sequential_vs_map_reduce,
    run_map_reduce,
)
from langgraph_service.advanced.parallel_graph import (
    benchmark_sequential_vs_parallel,
    build_parallel_graph,
    run_parallel_graph,
)
from langgraph_service.advanced.subgraphs import (
    SUBGRAPH_BUILDERS,
    build_billing_subgraph,
    build_knowledge_retrieval_subgraph,
    build_refund_subgraph,
    build_technical_subgraph,
    run_subgraph,
)
from langgraph_service.advanced.support_workflow import (
    build_integrated_support_workflow,
    run_integrated_support_workflow,
)

ADVANCED_GRAPH_BUILDERS = {
    "cyclic": build_cyclic_graph,
    "parallel": build_parallel_graph,
    "fan_out": build_fan_out_graph,
    "dynamic": build_dynamic_parallel_graph,
    "command": build_command_graph,
    "map_reduce": build_map_reduce_graph,
    "support": build_integrated_support_workflow,
    "refund_subgraph": build_refund_subgraph,
    "billing_subgraph": build_billing_subgraph,
    "technical_subgraph": build_technical_subgraph,
    "knowledge_subgraph": build_knowledge_retrieval_subgraph,
}


def get_advanced_mermaid(graph_name: str) -> str:
    key = graph_name.strip().lower()
    fn = ADVANCED_GRAPH_BUILDERS.get(key)
    if fn is None:
        raise ValueError(
            f"Unknown advanced graph '{graph_name}'. Supported: {', '.join(sorted(ADVANCED_GRAPH_BUILDERS))}."
        )
    return fn().get_graph().draw_mermaid()


__all__ = [
    "ADVANCED_GRAPH_BUILDERS",
    "SUBGRAPH_BUILDERS",
    "benchmark_sequential_vs_parallel",
    "build_command_graph",
    "build_cyclic_graph",
    "build_dynamic_parallel_graph",
    "build_fan_out_graph",
    "build_integrated_support_workflow",
    "build_map_reduce_graph",
    "build_parallel_graph",
    "compare_sequential_vs_map_reduce",
    "get_advanced_mermaid",
    "run_command_graph",
    "run_cyclic_graph",
    "run_dynamic_parallel",
    "run_fan_out_graph",
    "run_integrated_support_workflow",
    "run_map_reduce",
    "run_parallel_graph",
    "run_subgraph",
]
