"""Independently executable offline examples for Multi-Agent Orchestration."""

from __future__ import annotations

from langgraph_service.multi_agent.architectures.blackboard import run_blackboard_architecture
from langgraph_service.multi_agent.architectures.debate import run_debate_architecture
from langgraph_service.multi_agent.architectures.generator_critic import run_generator_critic
from langgraph_service.multi_agent.architectures.hierarchical import run_hierarchical_architecture
from langgraph_service.multi_agent.architectures.swarm import run_swarm_architecture
from langgraph_service.multi_agent.delegation import compare_agent_embedding_patterns
from langgraph_service.multi_agent.evaluator import evaluate_specialist_routing
from langgraph_service.multi_agent.state import compare_state_isolation_modes

if __name__ == "__main__":
    print("State Modes:", compare_state_isolation_modes())
    print("Embedding Patterns:", compare_agent_embedding_patterns())
    print("Routing Eval:", evaluate_specialist_routing())
    print("Debate Winner:", run_debate_architecture("Cannot access account after renewing")["judge_selection"])
    print("Generator-Critic:", run_generator_critic("Duplicate payment refund")["accepted"])
    print("Swarm Chain:", run_swarm_architecture("Duplicate charge")["agent_chain"])
    print("Hierarchical Keys:", list(run_hierarchical_architecture("Charged twice & cannot access Pro")["agent_results"].keys()))
    print("Blackboard Facts:", len(run_blackboard_architecture("Check duplicate payment")["blackboard"]["known_facts"]))
