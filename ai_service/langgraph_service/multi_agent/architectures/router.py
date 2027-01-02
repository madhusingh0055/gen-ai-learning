"""Router multi-agent architecture: START -> Router -> Selected Specialist -> END."""

from __future__ import annotations

from typing import Any

from langgraph_service.multi_agent.agents.supervisor import build_default_registry
from langgraph_service.multi_agent.budget_manager import MultiAgentBudget
from langgraph_service.multi_agent.communication import make_agent_message


def deterministic_specialist_route(message: str) -> str:
    low = message.lower()
    if any(k in low for k in ("refund", "money back", "reimburse")):
        return "refund_agent"
    if any(k in low for k in ("charge", "billing", "invoice", "payment", "twice", "duplicate")):
        return "billing_agent"
    if any(k in low for k in ("crash", "error", "err-", "bug", "access")):
        return "technical_agent"
    if any(k in low for k in ("account", "plan", "subscription", "ticket")):
        return "account_agent"
    return "knowledge_agent"


def run_router_architecture(
    message: str,
    *,
    customer_id: str | None = None,
    budget: MultiAgentBudget | None = None,
) -> dict[str, Any]:
    b = budget or MultiAgentBudget()
    reg = build_default_registry()
    selected = deterministic_specialist_route(message)
    req_msg = make_agent_message(
        sender="router",
        recipient=selected,
        message_type="task_request",
        payload={"objective": message, "customer_id": customer_id},
    )
    res = reg.invoke(selected, objective=message, customer_id=customer_id, budget=b)
    return {
        "architecture": "router",
        "selected_agent": selected,
        "agent_messages": [req_msg],
        "agent_results": {selected: res},
        "final_response": res["summary"],
        "evidence_refs": res.get("evidence_refs", []),
        "pending_approvals": [res["proposed_action"]] if res.get("proposed_action") else [],
        "status": res["status"],
        **b.summary(),
    }
