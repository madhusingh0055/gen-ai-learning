"""Shared Blackboard architecture with verified facts vs. unverified hypotheses."""

from __future__ import annotations

from typing import Any

from langgraph_service.multi_agent.agents.supervisor import build_default_registry
from langgraph_service.multi_agent.budget_manager import MultiAgentBudget


def run_blackboard_architecture(objective: str, *, customer_id: str | None = None) -> dict[str, Any]:
    budget = MultiAgentBudget()
    reg = build_default_registry()
    board: dict[str, Any] = {
        "objective": objective,
        "known_facts": [],
        "evidence_refs": [],
        "open_questions": [objective],
        "candidate_hypotheses": [],
        "completed_tasks": [],
        "proposed_actions": [],
        "unresolved_conflicts": [],
    }

    contributors = ["account_agent", "billing_agent", "knowledge_agent", "refund_agent"]
    for agent_id in contributors:
        res = reg.invoke(agent_id, objective=objective, customer_id=customer_id, budget=budget)
        board["completed_tasks"].append(agent_id)
        for ref in res.get("evidence_refs", []):
            if ref not in board["evidence_refs"]:
                board["evidence_refs"].append(ref)
        # Only verified/completed specialist outputs enter known_facts; proposals stay separate!
        if res.get("status") == "completed":
            board["known_facts"].append({"source": agent_id, "fact": res["summary"], "verified": True})
        elif res.get("proposed_action"):
            board["proposed_actions"].append(res["proposed_action"])
        else:
            board["unresolved_conflicts"].append({"source": agent_id, "note": res["summary"]})

    board["open_questions"] = []
    status = "needs_approval" if board["proposed_actions"] else "completed"
    return {
        "architecture": "blackboard",
        "objective": objective,
        "blackboard": board,
        "pending_approvals": board["proposed_actions"],
        "final_response": " | ".join(f["fact"] for f in board["known_facts"]),
        "status": status,
        "note": "Assumptions stay in candidate_hypotheses; only verified outputs enter known_facts.",
        **budget.summary(),
    }
