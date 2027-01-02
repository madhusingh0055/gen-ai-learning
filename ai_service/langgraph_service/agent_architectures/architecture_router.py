"""Architecture router preferring the simplest reliable execution architecture."""

from __future__ import annotations

import re
from typing import Any, Callable

from langgraph_service.agent_architectures.schemas import ArchitectureRouteDecision
from rag_service.intelligent_rag.prompts import call_structured_judge

ROUTER_PROMPT = (
    "Select the SIMPLEST CloudDesk architecture that reliably completes the objective: "
    "direct_response, basic_rag, react, plan_execute, replan, reflection, reflexion, "
    "evaluator_optimizer, compiler, tree_search, autonomous_task, clarification, human_escalation. "
    'Return ONLY JSON: {"architecture": "...", "explanation": "..."}.'
)


def deterministic_architecture_route(objective: str) -> dict[str, Any]:
    clean = objective.strip()
    if not clean:
        raise ValueError("objective cannot be empty.")
    low = clean.lower()
    if re.match(r"^\s*(hi|hello|hey|thanks?)[.!?\s]*$", low):
        return {"architecture": "direct_response", "explanation": "Simple greeting.", "router_type": "deterministic"}
    if "delete customer" in low or "escalat" in low or "dispute" in low:
        return {"architecture": "human_escalation", "explanation": "Sensitive/restricted request requires human handling.", "router_type": "deterministic"}
    if any(k in low for k in ("critique", "revise", "improve draft")):
        return {"architecture": "reflection", "explanation": "Iterative critique and revision.", "router_type": "deterministic"}
    if len(clean.split()) <= 5 and re.search(r"\b(it|that|this)\b", low):
        return {"architecture": "clarification", "explanation": "Ambiguous reference.", "router_type": "deterministic"}
    if any(k in low for k in ("cannot access", "multiple hypotheses", "diagnose", "troubleshoot")):
        return {"architecture": "tree_search", "explanation": "Multiple competing diagnostic hypotheses.", "router_type": "deterministic"}
    if any(k in low for k in ("independent", "parallel", "dependencies", "compiler")):
        return {"architecture": "compiler", "explanation": "Dependency-aware parallel task DAG.", "router_type": "deterministic"}
    if any(k in low for k in ("unresolved support issues", "resolution report", "all open")):
        return {"architecture": "autonomous_task", "explanation": "Goal-oriented multi-task investigation.", "router_type": "deterministic"}
    if any(k in low for k in ("previous feedback", "lesson", "repeated failure")):
        return {"architecture": "reflexion", "explanation": "Apply episodic feedback across attempts.", "router_type": "deterministic"}
    if any(k in low for k in ("high-quality", "polish", "formal email", "evaluator")):
        return {"architecture": "evaluator_optimizer", "explanation": "Separate generator and evaluator quality control.", "router_type": "deterministic"}
    if any(k in low for k in ("duplicate payment", "investigate", "plan")):
        return {"architecture": "plan_execute", "explanation": "Multi-step investigation benefits from explicit planning.", "router_type": "deterministic"}
    if any(k in low for k in ("why was my", "status of", "cust_", "pay_", "ref_")):
        return {"architecture": "react", "explanation": "Dynamic observation-driven tool lookup.", "router_type": "deterministic"}
    return {"architecture": "basic_rag", "explanation": "Simplest grounded retrieval path.", "router_type": "deterministic"}


def route_architecture(
    objective: str,
    *,
    use_llm: bool = False,
    llm_fn: Callable[[str, str], tuple[str, dict[str, int] | None]] | None = None,
) -> dict[str, Any]:
    if use_llm:
        try:
            dec = call_structured_judge(ROUTER_PROMPT, f"Objective: {objective.strip()}", ArchitectureRouteDecision, llm_fn=llm_fn)
            return {**dec.model_dump(), "router_type": "llm"}
        except Exception:
            pass
    return deterministic_architecture_route(objective)
