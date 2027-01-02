"""Reflection agent: Generate -> Critique -> Revise -> Evaluate (max 3 revisions)."""

from __future__ import annotations

from typing import Any, Callable

from langgraph.graph import END, START, StateGraph

from langgraph_service.agent_architectures.budget_manager import BudgetManager
from langgraph_service.agent_architectures.schemas import MAX_REFLECTIONS
from langgraph_service.agent_architectures.state import AgentArchitectureState


def build_reflection_graph(
    *,
    generate_fn: Callable[[str, str, int], str] | None = None,
    critique_fn: Callable[[str, str], dict[str, Any]] | None = None,
    max_revisions: int = MAX_REFLECTIONS,
):
    gen = generate_fn or (
        lambda obj, fb, it: (
            f"Draft v{it}: Refund eligibility verified against payment records [pay_004] and policy [D001]."
            if it >= 2
            else "Draft v1: You might get a refund."
        )
    )
    crit = critique_fn or (
        lambda obj, ans: {
            "accepted": ("[D001]" in ans and "[pay_004]" in ans) or "verified" in ans.lower(),
            "score": 0.92 if "[D001]" in ans else 0.45,
            "issues": [] if "[D001]" in ans else ["Missing policy citation [D001]"],
            "required_improvements": [] if "[D001]" in ans else ["Include policy citation [D001]"],
            "needs_more_evidence": False,
        }
    )

    def generate_node(state: AgentArchitectureState) -> dict[str, Any]:
        it = int(state.get("iteration", 0)) + 1
        fb = str((state.get("evaluation_feedback") or {}).get("required_improvements") or "")
        ans = gen(state["objective"], fb, it)
        return {"candidate_answer": ans, "iteration": it, "execution_trace": [{"step": "generate", "iteration": it}]}

    def critique_node(state: AgentArchitectureState) -> dict[str, Any]:
        c = crit(state["objective"], state.get("candidate_answer", ""))
        return {"evaluation_feedback": c, "execution_trace": [{"step": "critique", "accepted": c.get("accepted"), "needs_more_evidence": c.get("needs_more_evidence", False)}]}

    def after_critique(state: AgentArchitectureState) -> str:
        c = state.get("evaluation_feedback") or {}
        if c.get("accepted"):
            return "accept"
        # Do NOT keep regenerating prose when the real problem is missing evidence!
        if c.get("needs_more_evidence"):
            return "stop_needs_evidence"
        if int(state.get("iteration", 1)) >= max_revisions:
            return "stop_limit"
        return "revise"

    def accept_node(state: AgentArchitectureState) -> dict[str, Any]:
        return {"final_answer": state.get("candidate_answer", ""), "status": "accepted", "execution_trace": [{"step": "accept"}]}

    def stop_evidence_node(state: AgentArchitectureState) -> dict[str, Any]:
        return {"final_answer": state.get("candidate_answer", ""), "status": "needs_more_evidence", "execution_trace": [{"step": "stop_needs_evidence"}]}

    def stop_limit_node(state: AgentArchitectureState) -> dict[str, Any]:
        return {"final_answer": state.get("candidate_answer", ""), "status": "max_revisions_reached", "execution_trace": [{"step": "stop_limit"}]}

    b = StateGraph(AgentArchitectureState)
    b.add_node("generate", generate_node)
    b.add_node("critique", critique_node)
    b.add_node("accept", accept_node)
    b.add_node("stop_needs_evidence", stop_evidence_node)
    b.add_node("stop_limit", stop_limit_node)
    b.add_edge(START, "generate")
    b.add_edge("generate", "critique")
    b.add_conditional_edges(
        "critique",
        after_critique,
        {"accept": "accept", "revise": "generate", "stop_needs_evidence": "stop_needs_evidence", "stop_limit": "stop_limit"},
    )
    b.add_edge("accept", END)
    b.add_edge("stop_needs_evidence", END)
    b.add_edge("stop_limit", END)
    return b.compile()


def run_reflection_agent(objective: str, *, max_revisions: int = MAX_REFLECTIONS, **kwargs: Any) -> dict[str, Any]:
    budget = BudgetManager(max_reflections=max_revisions)
    out = build_reflection_graph(max_revisions=max_revisions, **kwargs).invoke(
        {"original_request": objective, "objective": objective, "messages": [], "iteration": 0, "execution_trace": []},
        config={"recursion_limit": 20},
    )
    budget.reflections = max(0, int(out.get("iteration", 1)) - 1)
    return {
        "architecture": "reflection",
        "objective": objective,
        "final_answer": out.get("final_answer", ""),
        "evaluation_feedback": out.get("evaluation_feedback", {}),
        "iterations": out.get("iteration", 0),
        "status": out.get("status", "completed"),
        "execution_trace": out.get("execution_trace", []),
        **budget.summary(),
    }
