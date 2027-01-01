"""Deterministic citation validation + LLM-based factual grounding grader.

Key concepts for learning:
- Two complementary checks:
  1. Deterministic citation validation: guarantees every `[D001]` ID cited in
     the answer actually existed in retrieved context (100% reliable, 0 LLM calls).
  2. LLM claim-level grounding judge: checks whether claims are supported,
     unsupported, contradicted, or omit key policy conditions.
- Important limitation:
  - An LLM grader CAN make mistakes (false accepts or false rejects). Always
    combine it with deterministic checks and independent human-labeled eval sets.
"""

from __future__ import annotations

from typing import Any, Callable

from rag_service.intelligent_rag.prompts import (
    GROUNDING_GRADER_SYSTEM_PROMPT,
    call_structured_judge,
    format_docs_for_judge,
)
from rag_service.intelligent_rag.schemas import GroundingGrade
from rag_service.intelligent_rag.state import BudgetTracker
from rag_service.pipeline import extract_citations


def validate_citations_deterministic(
    answer: str,
    documents: list[dict[str, Any]],
) -> dict[str, Any]:
    """Deterministically check whether cited document IDs exist in retrieved docs."""
    valid_ids = {str(d.get("document_id", "")) for d in documents if d.get("document_id")}
    cited = extract_citations(answer)
    valid_citations = [cid for cid in cited if cid in valid_ids]
    invalid_citations = [cid for cid in cited if cid not in valid_ids]
    return {
        "cited_ids": cited,
        "valid_citations": valid_citations,
        "invalid_citations": invalid_citations,
    }


def grade_grounding(
    answer: str,
    documents: list[dict[str, Any]],
    *,
    budget: BudgetTracker | None = None,
    llm_fn: Callable[[str, str], tuple[str, dict[str, int] | None]] | None = None,
) -> dict[str, Any]:
    """Verify factual grounding combining deterministic citation checks + LLM judge."""
    clean_answer = answer.strip()
    if not clean_answer:
        raise ValueError("Answer cannot be empty.")

    cit_check = validate_citations_deterministic(clean_answer, documents)
    if not documents:
        return {
            "grounded": False,
            "supported_claims": [],
            "unsupported_claims": ["No source documents were provided to verify the answer."],
            "contradicted_claims": [],
            "invalid_citations": cit_check["invalid_citations"],
            "omitted_conditions": [],
            "explanation": "Cannot verify factual grounding without source documents.",
            "grader_note": "LLM graders can make mistakes; validate on human-labeled cases.",
        }

    user_content = (
        f"Draft answer:\n{clean_answer}\n\n"
        f"Retrieved source documents:\n{format_docs_for_judge(documents)}"
    )
    grade = call_structured_judge(
        GROUNDING_GRADER_SYSTEM_PROMPT,
        user_content,
        GroundingGrade,
        budget=budget,
        llm_fn=llm_fn,
    )
    merged_invalid = list(dict.fromkeys([*cit_check["invalid_citations"], *grade.invalid_citations]))
    grounded = bool(
        grade.grounded
        and not merged_invalid
        and not grade.unsupported_claims
        and not grade.contradicted_claims
    )
    out = grade.model_dump()
    out["invalid_citations"] = merged_invalid
    out["valid_citations"] = cit_check["valid_citations"]
    out["grounded"] = grounded
    out["grader_note"] = "LLM graders can make mistakes; validate on human-labeled cases."
    return out
