"""Multi-Agent Orchestration package for CloudDesk AI Service."""

from langgraph_service.multi_agent.agents.supervisor import build_default_registry
from langgraph_service.multi_agent.architectures.blackboard import run_blackboard_architecture
from langgraph_service.multi_agent.architectures.collaborative import run_collaborative_agents
from langgraph_service.multi_agent.architectures.debate import run_debate_architecture
from langgraph_service.multi_agent.architectures.generator_critic import run_generator_critic
from langgraph_service.multi_agent.architectures.handoff import build_handoff_graph, run_handoff_architecture
from langgraph_service.multi_agent.architectures.hierarchical import run_hierarchical_architecture
from langgraph_service.multi_agent.architectures.orchestrator_worker import run_orchestrator_worker
from langgraph_service.multi_agent.architectures.router import run_router_architecture
from langgraph_service.multi_agent.architectures.supervisor_worker import build_supervisor_worker_graph, run_supervisor_worker
from langgraph_service.multi_agent.architectures.swarm import run_swarm_architecture
from langgraph_service.multi_agent.evaluator import evaluate_specialist_routing

MULTI_AGENT_GRAPHS = {
    "supervisor": build_supervisor_worker_graph,
    "handoff": build_handoff_graph,
}


def get_multi_agent_mermaid(architecture: str) -> str:
    key = architecture.strip().lower()
    fn = MULTI_AGENT_GRAPHS.get(key)
    if fn is None:
        raise ValueError(f"Unknown graph '{architecture}'. Supported: {sorted(MULTI_AGENT_GRAPHS)}.")
    return fn().get_graph().draw_mermaid()


def execute_multi_agent(
    message: str,
    *,
    architecture: str = "supervisor",
    customer_id: str | None = None,
) -> dict:
    key = architecture.strip().lower()
    if key == "router":
        return run_router_architecture(message, customer_id=customer_id)
    if key == "supervisor":
        return run_supervisor_worker(message, customer_id=customer_id)
    if key == "hierarchical":
        return run_hierarchical_architecture(message, customer_id=customer_id)
    if key == "handoff":
        return run_handoff_architecture(message, customer_id=customer_id)
    if key == "swarm":
        return run_swarm_architecture(message, customer_id=customer_id)
    if key == "collaborative":
        return run_collaborative_agents(message, customer_id=customer_id)
    if key == "generator_critic":
        return run_generator_critic(message)
    if key == "debate":
        return run_debate_architecture(message)
    if key == "orchestrator":
        return run_orchestrator_worker(message, customer_id=customer_id)
    if key == "blackboard":
        return run_blackboard_architecture(message, customer_id=customer_id)
    raise ValueError(f"Unsupported multi-agent architecture '{architecture}'.")


__all__ = [
    "MULTI_AGENT_GRAPHS",
    "build_default_registry",
    "build_handoff_graph",
    "build_supervisor_worker_graph",
    "evaluate_specialist_routing",
    "execute_multi_agent",
    "get_multi_agent_mermaid",
    "run_blackboard_architecture",
    "run_collaborative_agents",
    "run_debate_architecture",
    "run_generator_critic",
    "run_handoff_architecture",
    "run_hierarchical_architecture",
    "run_orchestrator_worker",
    "run_router_architecture",
    "run_supervisor_worker",
    "run_swarm_architecture",
]
