"""Escalation Agent — routes unresolved or sensitive issues to human review."""

from __future__ import annotations

import time
from typing import Any

from langgraph_service.human_in_loop.escalation import create_escalation
from langgraph_service.multi_agent.budget_manager import MultiAgentBudget
from langgraph_service.multi_agent.schemas import AgentDefinition, SpecialistResult

ESCALATION_DEF = AgentDefinition(
    agent_id="escalation_agent",
    name="Escalation Agent",
    description="Prepares human escalation records for unresolved, conflicting, or restricted issues.",
    capabilities=["escalation", "human_review"],
    allowed_tools=[],
    max_iterations=1,
)


def run_escalation_agent(
    objective: str,
    *,
    thread_id: str = "multi-agent-esc",
    customer_id: str | None = None,
    evidence_refs: list[str] | None = None,
    reason: str = "Unresolved multi-agent escalation.",
    task_id: str = "T-ESC",
    budget: MultiAgentBudget | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if budget:
        err = budget.try_consume_agent()
        if err:
            return SpecialistResult(agent_id="escalation_agent", task_id=task_id, status="failed", summary=err, error=err).model_dump()
    esc = create_escalation(
        thread_id=thread_id,
        customer_id=customer_id,
        issue_summary=objective[:200],
        reason=reason,
        evidence_refs=evidence_refs or [],
    )
    return SpecialistResult(
        agent_id="escalation_agent",
        task_id=task_id,
        status="escalated",
        summary=f"Escalated to human queue ({esc['escalation_id']}). Not yet human-reviewed.",
        evidence_refs=evidence_refs or [],
        data={"escalation": esc},
        duration_ms=round((time.perf_counter() - t0) * 1000, 2),
    ).model_dump()
