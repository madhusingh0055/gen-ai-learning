"""Generator-Critic two-agent architecture (max 3 revisions)."""

from __future__ import annotations

from typing import Any

from langgraph_service.multi_agent.agents.verification_agent import run_verification_agent
from langgraph_service.multi_agent.budget_manager import MultiAgentBudget


def run_generator_critic(
    objective: str,
    *,
    evidence_refs: list[str] | None = None,
    max_revisions: int = 3,
) -> dict[str, Any]:
    budget = MultiAgentBudget()
    refs = evidence_refs or ["D001", "D004"]
    trace: list[dict[str, Any]] = []
    answer = ""
    accepted = False
    feedback: dict[str, Any] = {}

    for rev in range(1, max_revisions + 1):
        budget.record_llm()
        if rev == 1:
            answer = "You might be eligible for a refund [D999]."
        else:
            answer = f"Duplicate payment refunds are reviewed under policy [{refs[0]}]. Please share your payment ID."
        ver = run_verification_agent(answer, refs, budget=budget)
        feedback = ver.get("data", {})
        accepted = bool(feedback.get("accepted"))
        trace.append({"revision": rev, "accepted": accepted, "invalid_citations": feedback.get("invalid_citations", [])})
        if accepted:
            break

    return {
        "architecture": "generator_critic",
        "objective": objective,
        "final_response": answer,
        "verification_feedback": feedback,
        "revisions": len(trace),
        "accepted": accepted,
        "status": "accepted" if accepted else "max_revisions_reached",
        "execution_trace": trace,
        **budget.summary(),
    }
