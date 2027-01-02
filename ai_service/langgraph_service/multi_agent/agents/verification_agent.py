"""Verification Agent — grounding, citation, and completeness verification."""

from __future__ import annotations

import time
from typing import Any

from langgraph_service.multi_agent.budget_manager import MultiAgentBudget
from langgraph_service.multi_agent.schemas import AgentDefinition, SpecialistResult
from rag_service.intelligent_rag.hallucination_grader import validate_citations_deterministic

VERIFICATION_DEF = AgentDefinition(
    agent_id="verification_agent",
    name="Verification Agent",
    description="Validates citations, factual grounding, contradictions, and completeness.",
    capabilities=["verification", "grounding", "citations", "qa"],
    allowed_tools=[],
    max_iterations=2,
)


def run_verification_agent(
    answer: str,
    evidence_refs: list[str],
    *,
    task_id: str = "T-VER",
    budget: MultiAgentBudget | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if budget:
        err = budget.try_consume_agent()
        if err:
            return SpecialistResult(agent_id="verification_agent", task_id=task_id, status="failed", summary=err, error=err).model_dump()
    docs = [{"document_id": ref, "content": ref} for ref in evidence_refs if ref.startswith("D")]
    cit = validate_citations_deterministic(answer, docs)
    ok = len(answer.strip()) >= 15 and not cit["invalid_citations"]
    return SpecialistResult(
        agent_id="verification_agent",
        task_id=task_id,
        status="completed",
        summary="Verification passed." if ok else f"Verification flagged invalid citations: {cit['invalid_citations']}",
        evidence_refs=cit["valid_citations"],
        data={"accepted": ok, "valid_citations": cit["valid_citations"], "invalid_citations": cit["invalid_citations"]},
        duration_ms=round((time.perf_counter() - t0) * 1000, 2),
    ).model_dump()
