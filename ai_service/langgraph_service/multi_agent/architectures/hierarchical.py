"""Hierarchical multi-agent architecture (nested domain supervisors, depth-capped)."""

from __future__ import annotations

from typing import Any

from langgraph_service.multi_agent.agents.account_agent import run_account_agent
from langgraph_service.multi_agent.agents.billing_agent import run_billing_agent
from langgraph_service.multi_agent.agents.knowledge_agent import run_knowledge_agent
from langgraph_service.multi_agent.agents.refund_agent import run_refund_agent
from langgraph_service.multi_agent.agents.technical_agent import run_technical_agent
from langgraph_service.multi_agent.agents.verification_agent import run_verification_agent
from langgraph_service.multi_agent.budget_manager import MultiAgentBudget
from langgraph_service.multi_agent.schemas import MAX_DELEGATION_DEPTH


def run_financial_supervisor(objective: str, *, customer_id: str | None, budget: MultiAgentBudget, depth: int = 1) -> dict[str, Any]:
    if depth > MAX_DELEGATION_DEPTH:
        return {"status": "failed", "error": "max_delegation_depth"}
    results: dict[str, Any] = {}
    low = objective.lower()
    if any(k in low for k in ("billing", "charge", "twice", "duplicate", "payment")):
        results["billing_agent"] = run_billing_agent(objective, customer_id=customer_id, budget=budget)
    if any(k in low for k in ("refund", "duplicate", "money back")):
        results["refund_agent"] = run_refund_agent(objective, customer_id=customer_id, budget=budget)
    return results


def run_support_supervisor(objective: str, *, customer_id: str | None, budget: MultiAgentBudget, depth: int = 1) -> dict[str, Any]:
    if depth > MAX_DELEGATION_DEPTH:
        return {"status": "failed", "error": "max_delegation_depth"}
    results: dict[str, Any] = {}
    low = objective.lower()
    if any(k in low for k in ("access", "crash", "error", "err-")):
        results["technical_agent"] = run_technical_agent(objective, customer_id=customer_id, budget=budget)
    if any(k in low for k in ("account", "subscription", "plan", "pro")):
        results["account_agent"] = run_account_agent(objective, customer_id=customer_id, budget=budget)
    return results


def run_hierarchical_architecture(objective: str, *, customer_id: str | None = None) -> dict[str, Any]:
    """Master Supervisor -> Financial Supervisor + Support Supervisor -> Knowledge -> Verification."""
    budget = MultiAgentBudget()
    all_results: dict[str, Any] = {}
    all_results.update(run_financial_supervisor(objective, customer_id=customer_id, budget=budget, depth=1))
    all_results.update(run_support_supervisor(objective, customer_id=customer_id, budget=budget, depth=1))
    all_results["knowledge_agent"] = run_knowledge_agent(objective, customer_id=customer_id, budget=budget)

    refs = sorted({r for res in all_results.values() for r in res.get("evidence_refs", [])})
    draft = " | ".join(f"[{aid}] {res.get('summary', '')}" for aid, res in all_results.items())
    ver = run_verification_agent(draft, refs, budget=budget)
    all_results["verification_agent"] = ver
    approvals = [res["proposed_action"] for res in all_results.values() if res.get("proposed_action")]

    return {
        "architecture": "hierarchical",
        "hierarchy": {
            "master_supervisor": ["financial_supervisor", "support_supervisor", "knowledge_agent", "verification_agent"],
            "financial_supervisor": ["billing_agent", "refund_agent"],
            "support_supervisor": ["technical_agent", "account_agent"],
        },
        "objective": objective,
        "agent_results": all_results,
        "evidence_refs": refs,
        "verification_feedback": ver.get("data", {}),
        "pending_approvals": approvals,
        "final_response": draft,
        "status": "needs_approval" if approvals else "completed",
        **budget.summary(),
    }
