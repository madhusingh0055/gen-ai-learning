"""Evaluator-Optimizer architecture separating generation from evaluation."""

from __future__ import annotations

from typing import Any, Callable

from langgraph_service.agent_architectures.budget_manager import BudgetManager
from rag_service.intelligent_rag.hallucination_grader import validate_citations_deterministic


def run_evaluator_optimizer(
    objective: str,
    *,
    documents: list[dict[str, Any]] | None = None,
    score_threshold: float = 0.8,
    max_iterations: int = 3,
    generator_fn: Callable[[str, str, int], str] | None = None,
    evaluator_fn: Callable[[str, str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Iteratively optimize candidate response until deterministic + evaluator checks pass."""
    budget = BudgetManager(max_iterations=max_iterations)
    docs = documents or [{"document_id": "D001", "content": "Duplicate charges qualify for refunds within 30 days."}]
    gen = generator_fn or (
        lambda obj, fb, it: (
            "Duplicate charges qualify for refunds within 30 days [D001]. Please provide your payment ID for verification."
            if it >= 2
            else "You can get a refund."
        )
    )
    evl = evaluator_fn or (
        lambda obj, ans: {
            "score": 0.9 if "[D001]" in ans and "30 days" in ans else 0.4,
            "grounded": "[D001]" in ans,
            "complete": "payment ID" in ans,
            "feedback": "" if "[D001]" in ans else "Cite [D001], mention 30 days, and ask for payment ID.",
        }
    )

    feedback = ""
    candidate = ""
    eval_out: dict[str, Any] = {}
    trace: list[dict[str, Any]] = []
    accepted = False

    for it in range(1, max_iterations + 1):
        budget.record_llm()
        candidate = gen(objective, feedback, it)
        budget.record_llm()
        eval_out = evl(objective, candidate)
        # Always pair LLM evaluation with deterministic citation validation!
        cit = validate_citations_deterministic(candidate, docs)
        eval_out["invalid_citations"] = cit["invalid_citations"]
        accepted = bool(
            float(eval_out.get("score", 0.0)) >= score_threshold
            and eval_out.get("grounded")
            and eval_out.get("complete")
            and not cit["invalid_citations"]
        )
        trace.append({"step": f"iter_{it}", "score": eval_out.get("score"), "accepted": accepted, "invalid_citations": cit["invalid_citations"]})
        if accepted:
            break
        feedback = str(eval_out.get("feedback") or "Improve grounding and completeness.")

    return {
        "architecture": "evaluator_optimizer",
        "objective": objective,
        "final_answer": candidate,
        "evaluation_feedback": eval_out,
        "accepted": accepted,
        "iterations": len(trace),
        "status": "accepted" if accepted else "threshold_not_met",
        "execution_trace": trace,
        **budget.summary(),
    }
