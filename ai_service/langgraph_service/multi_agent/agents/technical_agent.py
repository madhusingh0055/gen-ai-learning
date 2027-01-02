"""Technical Support Agent — error codes & troubleshooting diagnostics."""

from __future__ import annotations

import time
from typing import Any

from langgraph_service.multi_agent.budget_manager import MultiAgentBudget
from langgraph_service.multi_agent.schemas import AgentDefinition, SpecialistResult

TECHNICAL_DEF = AgentDefinition(
    agent_id="technical_agent",
    name="Technical Support Agent",
    description="Diagnoses crashes, error codes (ERR-401, ERR-503), and troubleshooting steps.",
    capabilities=["technical", "error_codes", "crashes", "troubleshooting"],
    allowed_tools=["bm25_search", "semantic_search", "hybrid_search"],
    max_iterations=3,
)


def run_technical_agent(
    objective: str,
    *,
    customer_id: str | None = None,
    task_id: str = "T-TECH",
    budget: MultiAgentBudget | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if budget:
        err = budget.try_consume_agent()
        if err:
            return SpecialistResult(agent_id="technical_agent", task_id=task_id, status="failed", summary=err, error=err).model_dump()
        budget.record_tool()
    low = objective.lower()
    if "err-401" in low or "auth" in low or "access" in low:
        summary = "Authentication/access issue detected [D007]: verify credentials, session token, and 2FA status."
        refs = ["D007", "D005"]
    else:
        summary = "Troubleshooting guide [D003]: clear desktop cache, update client, and retry."
        refs = ["D003"]
    return SpecialistResult(
        agent_id="technical_agent",
        task_id=task_id,
        status="completed",
        summary=summary,
        evidence_refs=refs,
        tools_executed=["bm25_search" if "err-" in low else "hybrid_search"],
        duration_ms=round((time.perf_counter() - t0) * 1000, 2),
    ).model_dump()
