"""Bounded structured retrieval planner producing observable steps (no hidden CoT)."""

from __future__ import annotations

from typing import Any, Callable

from langgraph_service.agentic_rag.prompts import PLANNER_SYSTEM_PROMPT
from langgraph_service.agentic_rag.retrieval_tools import TOOL_MAP
from langgraph_service.agentic_rag.schemas import (
    MAX_SUBQUESTIONS,
    MAX_TOOL_CALLS,
    PlanStep,
    RetrievalPlan,
)
from rag_service.intelligent_rag.prompts import call_structured_judge


def build_deterministic_plan(
    query: str,
    *,
    customer_id: str | None = None,
    payment_id: str | None = None,
) -> RetrievalPlan:
    """Fallback/offline structured planner respecting max subquestions & tool budgets."""
    low = query.lower()
    subquestions: list[str] = []
    steps: list[PlanStep] = []

    if customer_id:
        if "payment" in low or "charge" in low or "twice" in low:
            subquestions.append(f"What are the recent payments for {customer_id}?")
            steps.append(PlanStep(tool="get_payment_history", arguments={"customer_id": customer_id}, purpose="Verify live payment records"))
        if "refund" in low:
            subquestions.append(f"Does {customer_id} already have a refund request?")
            steps.append(PlanStep(tool="get_customer_refunds", arguments={"customer_id": customer_id}, purpose="Check existing refund records"))
    if payment_id:
        steps.append(PlanStep(tool="get_payment_details", arguments={"payment_id": payment_id}, purpose="Inspect specific payment record"))

    if "twice" in low or "duplicate" in low:
        subquestions.append("What is CloudDesk's duplicate payment refund policy?")
        steps.append(PlanStep(tool="hybrid_search", query="duplicate payment refund eligibility", purpose="Retrieve duplicate charge refund rules"))
    if "how long" in low or "timeline" in low or "days" in low:
        subquestions.append("What is the refund processing timeline?")
        steps.append(PlanStep(tool="semantic_search", query="refund processing timeline business days", purpose="Retrieve refund timing policy"))
    if "exception" in low or "compare" in low:
        subquestions.append("What policy exceptions apply?")
        steps.append(PlanStep(tool="parent_document_search", query=query, purpose="Retrieve full parent policy with exceptions"))

    if not steps:
        subquestions.append(query.strip())
        steps.append(PlanStep(tool="hybrid_search", query=query.strip(), purpose="Retrieve supporting CloudDesk knowledge"))

    return RetrievalPlan(
        objective=f"Gather verified evidence to answer: {query.strip()[:160]}",
        subquestions=subquestions[:MAX_SUBQUESTIONS],
        steps=steps[:MAX_TOOL_CALLS],
    )


def create_retrieval_plan(
    query: str,
    *,
    customer_id: str | None = None,
    payment_id: str | None = None,
    llm_fn: Callable[[str, str], tuple[str, dict[str, int] | None]] | None = None,
    use_llm: bool = True,
) -> dict[str, Any]:
    """Generate and validate a bounded retrieval plan (LLM or deterministic fallback)."""
    clean = query.strip()
    if not clean:
        raise ValueError("query cannot be empty.")

    if use_llm:
        try:
            prompt = f"Question: {clean}\nCustomer ID: {customer_id or 'none'}\nPayment ID: {payment_id or 'none'}"
            plan = call_structured_judge(PLANNER_SYSTEM_PROMPT, prompt, RetrievalPlan, llm_fn=llm_fn)
            # Validate every proposed tool against the read-only allowlist.
            safe_steps = [s for s in plan.steps if s.tool in TOOL_MAP][:MAX_TOOL_CALLS]
            plan = RetrievalPlan(
                objective=plan.objective,
                subquestions=plan.subquestions[:MAX_SUBQUESTIONS],
                steps=safe_steps,
            )
            return {**plan.model_dump(), "planner_type": "llm"}
        except Exception:
            pass

    plan = build_deterministic_plan(clean, customer_id=customer_id, payment_id=payment_id)
    return {**plan.model_dump(), "planner_type": "deterministic"}
