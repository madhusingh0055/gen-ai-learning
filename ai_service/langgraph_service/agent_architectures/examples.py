"""Independently executable examples for Advanced Agent Architectures."""

from __future__ import annotations

from langgraph_service.agent_architectures.evaluator import evaluate_architecture_router
from langgraph_service.agent_architectures.evaluator_optimizer import run_evaluator_optimizer
from langgraph_service.agent_architectures.llm_compiler import run_llm_compiler
from langgraph_service.agent_architectures.reflection_agent import run_reflection_agent
from langgraph_service.agent_architectures.reflexion_agent import run_reflexion_agent
from langgraph_service.agent_architectures.replanner import run_replanning_agent
from langgraph_service.agent_architectures.tree_of_thoughts import run_tree_of_thoughts

if __name__ == "__main__":
    print("Router eval:", evaluate_architecture_router())
    print("Replanning:", run_replanning_agent("Check duplicate payment")["plan_versions"])
    print("Reflection:", run_reflection_agent("Refund eligibility")["status"])
    print("Reflexion:", run_reflexion_agent("Refund eligibility")["attempts"])
    print("Eval-Opt:", run_evaluator_optimizer("Refund eligibility")["status"])
    print("Compiler waves:", run_llm_compiler("Investigate C001")["execution_waves"])
    print("ToT best:", run_tree_of_thoughts("Cannot access account after renewing subscription")["best_hypothesis"])
