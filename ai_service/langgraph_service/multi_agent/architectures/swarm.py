"""Decentralized Swarm-style LangGraph collaboration with loop & handoff guards."""

from __future__ import annotations

from typing import Any

from langgraph_service.multi_agent.agents.supervisor import build_default_registry
from langgraph_service.multi_agent.agents.verification_agent import run_verification_agent
from langgraph_service.multi_agent.budget_manager import MultiAgentBudget
from langgraph_service.multi_agent.schemas import MAX_HANDOFFS

SWARM_ALLOWED_NEXT: dict[str, list[str]] = {
    "account_agent": ["billing_agent", "technical_agent", "knowledge_agent"],
    "billing_agent": ["refund_agent", "knowledge_agent"],
    "refund_agent": ["knowledge_agent", "verification_agent"],
    "technical_agent": ["knowledge_agent", "verification_agent"],
    "knowledge_agent": ["verification_agent"],
    "verification_agent": [],
}


def run_swarm_architecture(
    objective: str,
    *,
    customer_id: str | None = None,
    max_handoffs: int = MAX_HANDOFFS,
) -> dict[str, Any]:
    budget = MultiAgentBudget(max_handoffs=max_handoffs)
    reg = build_default_registry()
    current = "account_agent"
    seen_edges: set[tuple[str, str]] = set()
    chain: list[str] = []
    results: dict[str, Any] = {}
    refs: list[str] = []

    while current:
        chain.append(current)
        if current == "verification_agent":
            draft = " | ".join(r.get("summary", "") for r in results.values())
            res = run_verification_agent(draft, refs, budget=budget)
            results[current] = res
            break
        res = reg.invoke(current, objective=objective, customer_id=customer_id, budget=budget)
        results[current] = res
        refs.extend([r for r in res.get("evidence_refs", []) if r not in refs])

        allowed = SWARM_ALLOWED_NEXT.get(current, [])
        nxt = allowed[0] if allowed else None
        if nxt is None:
            break
        if (current, nxt) in seen_edges or budget.try_consume_handoff() is not None:
            break
        seen_edges.add((current, nxt))
        current = nxt

    approvals = [r["proposed_action"] for r in results.values() if r.get("proposed_action")]
    return {
        "architecture": "swarm",
        "objective": objective,
        "agent_chain": chain,
        "agent_results": results,
        "evidence_refs": refs,
        "pending_approvals": approvals,
        "final_response": " -> ".join(f"{a}: {results[a]['summary']}" for a in chain if a != "verification_agent"),
        "status": "needs_approval" if approvals else "completed",
        "note": "Swarm-style decentralized routing inside LangGraph (not a distributed swarm platform).",
        **budget.summary(),
    }
