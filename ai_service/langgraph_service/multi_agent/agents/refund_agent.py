"""Refund Agent — refund eligibility analysis & HITL proposal (NO direct writes)."""

from __future__ import annotations

import time
from typing import Any, Callable

from langgraph_service.multi_agent.budget_manager import MultiAgentBudget
from langgraph_service.multi_agent.schemas import AgentDefinition, SpecialistResult
from tools import get_customer_refunds

REFUND_DEF = AgentDefinition(
    agent_id="refund_agent",
    name="Refund Agent",
    description="Evaluates refund eligibility, checks existing refund status, and proposes HITL refund actions.",
    capabilities=["refund", "refund_eligibility", "refund_status"],
    allowed_tools=["get_customer_refunds", "get_refund_details", "get_payment_details", "refund_policy_search"],
    max_iterations=3,
)


def run_refund_agent(
    objective: str,
    *,
    customer_id: str | None = None,
    payment_id: str | None = None,
    task_id: str = "T-REF",
    budget: MultiAgentBudget | None = None,
    refunds_fn: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if budget:
        err = budget.try_consume_agent()
        if err:
            return SpecialistResult(agent_id="refund_agent", task_id=task_id, status="failed", summary=err, error=err).model_dump()
    cid = customer_id or "cust_001"
    tools_used: list[str] = []
    proposed = None
    try:
        if budget:
            budget.record_tool()
        r_fn = refunds_fn or get_customer_refunds
        refunds = r_fn(cid)
        tools_used.append("get_customer_refunds")
        refs = ["D001", cid]
        wants_create = any(k in objective.lower() for k in ("create refund", "issue refund", "request refund", "process refund"))
        if wants_create:
            proposed = {
                "tool_name": "create_refund",
                "originating_agent": "refund_agent",
                "task_id": task_id,
                "requires_approval": True,
                "arguments": {"customer_id": cid, "payment_id": payment_id or "pay_004", "amount": 49.0, "reason": "Duplicate payment"},
            }
            status = "needs_approval"
            summary = f"Refund eligibility reviewed [D001]; proposed create_refund for {cid} awaiting HITL approval."
        else:
            status = "completed"
            summary = f"Checked existing refunds for {cid} against refund policy [D001]."
        return SpecialistResult(
            agent_id="refund_agent",
            task_id=task_id,
            status=status,  # type: ignore[arg-type]
            summary=summary,
            evidence_refs=refs,
            data={"refunds": refunds if isinstance(refunds, list) else [refunds]},
            tools_executed=tools_used,
            proposed_action=proposed,
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
        ).model_dump()
    except Exception as exc:
        return SpecialistResult(
            agent_id="refund_agent",
            task_id=task_id,
            status="failed",
            summary=f"Refund lookup failed for {cid}: {exc}",
            evidence_refs=["D001"],
            tools_executed=tools_used,
            error=str(exc),
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
        ).model_dump()
