"""Billing Agent — read-only billing & duplicate payment investigation."""

from __future__ import annotations

import time
from typing import Any, Callable

from langgraph_service.multi_agent.budget_manager import MultiAgentBudget
from langgraph_service.multi_agent.schemas import AgentDefinition, SpecialistResult
from tools import get_customer_details, get_payment_history

BILLING_DEF = AgentDefinition(
    agent_id="billing_agent",
    name="Billing Agent",
    description="Investigates duplicate charges, failed transactions, and payment history.",
    capabilities=["billing", "duplicate_payment", "payment_status", "invoices"],
    allowed_tools=["get_customer_details", "get_payment_history", "get_payment_details"],
    max_iterations=3,
)


def run_billing_agent(
    objective: str,
    *,
    customer_id: str | None = None,
    task_id: str = "T-BILL",
    budget: MultiAgentBudget | None = None,
    payment_fn: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if budget:
        err = budget.try_consume_agent()
        if err:
            return SpecialistResult(agent_id="billing_agent", task_id=task_id, status="failed", summary=err, error=err).model_dump()
    cid = customer_id or "cust_001"
    tools_used: list[str] = []
    data: dict[str, Any] = {"customer_id": cid}
    try:
        if budget:
            budget.record_tool()
        p_fn = payment_fn or get_payment_history
        payments = p_fn(cid)
        tools_used.append("get_payment_history")
        data["payments"] = payments if isinstance(payments, list) else [payments]
        summary = f"Billing check for {cid}: inspected {len(data['payments'])} payment record(s)."
        status = "completed"
        error = None
    except Exception as exc:
        summary = f"Billing lookup degraded for {cid}: {exc}"
        status = "failed"
        error = str(exc)
    return SpecialistResult(
        agent_id="billing_agent",
        task_id=task_id,
        status=status,  # type: ignore[arg-type]
        summary=summary,
        evidence_refs=[cid],
        data=data,
        tools_executed=tools_used,
        error=error,
        duration_ms=round((time.perf_counter() - t0) * 1000, 2),
    ).model_dump()
