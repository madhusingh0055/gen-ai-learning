"""Answer quality grader (relevance, completeness, clarity, and resolution).

Key concepts for learning:
- Grounding vs. answer relevance:
  - An answer can be **grounded** (every word copied from docs) yet **incomplete**
    (fails to answer part 2 of the user's question).
  - Conversely, an answer can be **relevant and fluent** yet **ungrounded**
    (invents a 90-day refund policy not present in any document).
  - Self-RAG checks BOTH independently.
"""

from __future__ import annotations

from typing import Any, Callable

from rag_service.intelligent_rag.prompts import ANSWER_GRADER_SYSTEM_PROMPT, call_structured_judge
from rag_service.intelligent_rag.schemas import AnswerGrade
from rag_service.intelligent_rag.state import BudgetTracker


def grade_answer(
    query: str,
    answer: str,
    *,
    budget: BudgetTracker | None = None,
    llm_fn: Callable[[str, str], tuple[str, dict[str, int] | None]] | None = None,
) -> dict[str, Any]:
    """Evaluate answer relevance, completeness, clarity, and user-request resolution."""
    clean_query = query.strip()
    clean_answer = answer.strip()
    if not clean_query or not clean_answer:
        raise ValueError("Both query and answer must be non-empty.")

    user_content = f"User question:\n{clean_query}\n\nAssistant answer:\n{clean_answer}"
    grade = call_structured_judge(
        ANSWER_GRADER_SYSTEM_PROMPT,
        user_content,
        AnswerGrade,
        budget=budget,
        llm_fn=llm_fn,
    )
    out = grade.model_dump()
    out["distinction_note"] = (
        "Evaluates relevance and completeness only, not factual grounding."
    )
    return out
