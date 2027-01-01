"""Document relevance and evidence sufficiency graders.

Key concepts for learning:
- Relevance vs. sufficiency:
  - A document can be **relevant** ("discusses refunds") yet **insufficient**
    (misses the specific exception the customer asked about).
  - Document grading removes noisy/irrelevant chunks BEFORE generation.
  - Evidence grading decides whether another retrieval attempt is needed.
- Warning:
  - Model-generated scores (0.0–1.0) are heuristic judgments, NOT calibrated
    probabilities.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from rag_service.intelligent_rag.prompts import (
    DOCUMENT_GRADER_SYSTEM_PROMPT,
    EVIDENCE_GRADER_SYSTEM_PROMPT,
    MAX_DOC_CHARS_FOR_JUDGE,
    call_structured_judge,
    format_docs_for_judge,
)
from rag_service.intelligent_rag.schemas import DocumentGrade, EvidenceGrade
from rag_service.intelligent_rag.state import BudgetTracker

MAX_GRADING_CONCURRENCY = 4


def grade_document(
    query: str,
    document: str,
    *,
    document_id: str = "",
    budget: BudgetTracker | None = None,
    llm_fn: Callable[[str, str], tuple[str, dict[str, int] | None]] | None = None,
) -> dict[str, Any]:
    """Grade one document's relevance to `query` using structured LLM judgment."""
    clean_query = query.strip()
    if not clean_query:
        raise ValueError("Query cannot be empty.")
    user_content = (
        f"User query: {clean_query}\n\n"
        f"<document id=\"{document_id or 'DOC'}\">\n{document[:MAX_DOC_CHARS_FOR_JUDGE]}\n</document>"
    )
    grade = call_structured_judge(
        DOCUMENT_GRADER_SYSTEM_PROMPT,
        user_content,
        DocumentGrade,
        budget=budget,
        llm_fn=llm_fn,
    )
    out = grade.model_dump()
    if document_id:
        out["document_id"] = document_id
    out["score_note"] = "Heuristic LLM assessment, not a calibrated probability."
    return out


def grade_documents_batch(
    query: str,
    documents: list[dict[str, Any]],
    *,
    budget: BudgetTracker | None = None,
    llm_fn: Callable[[str, str], tuple[str, dict[str, int] | None]] | None = None,
    max_workers: int = MAX_GRADING_CONCURRENCY,
) -> list[dict[str, Any]]:
    """Grade multiple retrieved documents with bounded concurrency."""
    if not documents:
        return []

    # Run sequentially when sharing a BudgetTracker so call counts stay strictly bounded.
    if budget is not None or len(documents) == 1:
        return [
            grade_document(
                query,
                str(doc.get("content", "")),
                document_id=str(doc.get("document_id", "")),
                budget=budget,
                llm_fn=llm_fn,
            )
            for doc in documents
        ]

    with ThreadPoolExecutor(max_workers=min(max_workers, len(documents))) as pool:
        futures = [
            pool.submit(
                grade_document,
                query,
                str(doc.get("content", "")),
                document_id=str(doc.get("document_id", "")),
                llm_fn=llm_fn,
            )
            for doc in documents
        ]
        return [fut.result() for fut in futures]


def filter_relevant_documents(
    documents: list[dict[str, Any]],
    grades: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Drop documents graded 'irrelevant' before answer generation."""
    kept: list[dict[str, Any]] = []
    for doc, gr in zip(documents, grades):
        if gr.get("relevance") in ("relevant", "partially_relevant"):
            kept.append(doc)
    return kept


def grade_evidence(
    query: str,
    documents: list[dict[str, Any]],
    *,
    budget: BudgetTracker | None = None,
    llm_fn: Callable[[str, str], tuple[str, dict[str, int] | None]] | None = None,
) -> dict[str, Any]:
    """Assess whether combined documents contain enough verified evidence to answer."""
    clean_query = query.strip()
    if not clean_query:
        raise ValueError("Query cannot be empty.")
    if not documents:
        return {
            "sufficient": False,
            "covered_info": [],
            "missing_info": ["No relevant documents available."],
            "contradictions": [],
            "suggested_query": clean_query,
            "explanation": "Zero relevant documents retrieved.",
        }
    user_content = (
        f"User query: {clean_query}\n\n"
        f"Retrieved documents:\n{format_docs_for_judge(documents)}"
    )
    grade = call_structured_judge(
        EVIDENCE_GRADER_SYSTEM_PROMPT,
        user_content,
        EvidenceGrade,
        budget=budget,
        llm_fn=llm_fn,
    )
    return grade.model_dump()
