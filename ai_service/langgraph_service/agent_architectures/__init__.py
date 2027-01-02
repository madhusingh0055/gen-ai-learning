"""Advanced Autonomous Agent Architectures package."""

from langgraph_service.agent_architectures.architecture_router import (
    deterministic_architecture_route,
    route_architecture,
)
from langgraph_service.agent_architectures.autonomous_agent import run_autonomous_agent
from langgraph_service.agent_architectures.evaluator import evaluate_architecture_router
from langgraph_service.agent_architectures.evaluator_optimizer import run_evaluator_optimizer
from langgraph_service.agent_architectures.llm_compiler import run_llm_compiler
from langgraph_service.agent_architectures.plan_execute import build_plan_execute_graph, run_plan_execute
from langgraph_service.agent_architectures.react_agent import build_react_graph, run_react_agent
from langgraph_service.agent_architectures.reflection_agent import build_reflection_graph, run_reflection_agent
from langgraph_service.agent_architectures.reflexion_agent import run_reflexion_agent
from langgraph_service.agent_architectures.replanner import run_replanning_agent
from langgraph_service.agent_architectures.tree_of_thoughts import run_tree_of_thoughts

ARCH_GRAPH_BUILDERS = {
    "react": build_react_graph,
    "plan_execute": build_plan_execute_graph,
    "reflection": build_reflection_graph,
}


def get_architecture_mermaid(architecture: str) -> str:
    key = architecture.strip().lower()
    fn = ARCH_GRAPH_BUILDERS.get(key)
    if fn is None:
        raise ValueError(f"Unknown graph '{architecture}'. Supported: {sorted(ARCH_GRAPH_BUILDERS)}.")
    return fn().get_graph().draw_mermaid()


def execute_architecture(
    objective: str,
    *,
    architecture: str = "auto",
    customer_id: str | None = None,
) -> dict:
    chosen = route_architecture(objective)["architecture"] if architecture == "auto" else architecture
    if chosen == "react":
        return run_react_agent(objective, customer_id=customer_id)
    if chosen == "plan_execute":
        return run_plan_execute(objective, customer_id=customer_id)
    if chosen == "replan":
        return run_replanning_agent(objective, customer_id=customer_id)
    if chosen == "reflection":
        return run_reflection_agent(objective)
    if chosen == "reflexion":
        return run_reflexion_agent(objective)
    if chosen == "evaluator_optimizer":
        return run_evaluator_optimizer(objective)
    if chosen == "compiler":
        return run_llm_compiler(objective, customer_id=customer_id)
    if chosen == "tree_search":
        return run_tree_of_thoughts(objective)
    if chosen == "autonomous_task":
        return run_autonomous_agent(objective, customer_id=customer_id)
    return {
        "architecture": chosen,
        "objective": objective,
        "final_answer": f"Routed to '{chosen}'. Use the corresponding CloudDesk endpoint or human review queue.",
        "status": "routed",
    }


__all__ = [
    "ARCH_GRAPH_BUILDERS",
    "build_plan_execute_graph",
    "build_react_graph",
    "build_reflection_graph",
    "deterministic_architecture_route",
    "evaluate_architecture_router",
    "execute_architecture",
    "get_architecture_mermaid",
    "route_architecture",
    "run_autonomous_agent",
    "run_evaluator_optimizer",
    "run_llm_compiler",
    "run_plan_execute",
    "run_react_agent",
    "run_reflection_agent",
    "run_reflexion_agent",
    "run_replanning_agent",
    "run_tree_of_thoughts",
]
