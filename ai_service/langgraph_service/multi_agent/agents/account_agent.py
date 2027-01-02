"""Account Agent — customer status, subscription plans, and open tickets."""

from __future__ import annotations

import time
from typing import Any, Callable

from langgraph_service.multi_agent.budget_manager import MultiAgentBudget
from langgraph_service.multi_agent.schemas import AgentDefinition, SpecialistResult
from tools import get_customer_details, get_customer_tickets

ACCOUNT_DEF = AgentDefinition(
    agent_id="account_agent",
    name="Account Agent",
    description="Checks account status, subscription plans, and open support tickets.",
    capabilities=["account", "subscription", "plans", "tickets"],
    allowed_tools=["get_customer_details", "get_customer_tickets", "account_policy_search"],
    max_iterations=3,
)


def run_account_agent(
    objective: str,
    *,
    customer_id: str | None = None,
    task_id: str = "T-ACCT",
    budget: MultiAgentBudget | None = None,
    customer_fn: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if budget:
        err = budget.try_consume_agent()
        if err:
            return SpecialistResult(agent_id="account_agent", task_id=task_id, status="failed", summary=err, error=err).model_dump()
    cid = customer_id or "cust_001"
    try:
        if budget:
            budget.record_tool()
        c_fn = customer_fn or get_customer_details
        cust = c_fn(cid)
        return SpecialistResult(
            agent_id="account_agent",
            task_id=task_id,
            status="completed",
            summary=f"Retrieved account status & plan details for {cid} [D002].",
            evidence_refs=[cid, "D002"],
            data={"customer": cust},
            tools_executed=["get_customer_details"],
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
        ).model_dump()
    except Exception as exc:
        return SpecialistResult(
            agent_id="account_agent",
            task_id=task_id,
            status="failed",
            summary=f"Account lookup failed for {cid}: {exc}",
            tools_executed=["get_customer_details"],
            error=str(exc),
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
        ).model_dump()
