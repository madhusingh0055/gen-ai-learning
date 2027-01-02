"""AgenticRAGState extending MessagesState with deterministic reducers."""

from __future__ import annotations

from operator import add
from typing import Annotated, Any

from langgraph.graph import MessagesState


def merge_evidence(existing: list[dict[str, Any]] | None, incoming: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Order-independent deduplicating evidence reducer (keyed by source_id/chunk_id)."""
    merged: dict[str, dict[str, Any]] = {}
    for item in [*(existing or []), *(incoming or [])]:
        key = str(
            item.get("chunk_id")
            or f"{item.get('source_type', '')}:{item.get('source_id', '')}:{str(item.get('content', ''))[:80]}"
        )
        if key not in merged or float(item.get("relevance_score", 0.0)) > float(merged[key].get("relevance_score", 0.0)):
            merged[key] = item
    return sorted(
        merged.values(),
        key=lambda d: (-float(d.get("relevance_score", 0.0)), str(d.get("evidence_id", ""))),
    )


class AgenticRAGState(MessagesState):
    """Shared state across adaptive, corrective, self-RAG, and full agentic graphs."""

    original_query: str
    current_query: str
    customer_id: str | None
    payment_id: str | None
    intent: str
    route: str
    retrieval_plan: list[dict[str, Any]]
    subquestions: list[str]
    evidence: Annotated[list[dict[str, Any]], merge_evidence]
    tool_results: Annotated[list[dict[str, Any]], add]
    selected_strategies: Annotated[list[str], add]
    attempted_calls: Annotated[list[str], add]
    evidence_grade: dict[str, Any]
    grounding_grade: dict[str, Any]
    answer_grade: dict[str, Any]
    final_answer: str
    pending_action: dict[str, Any] | None
    iteration: int
    retrieval_attempts: int
    generation_attempts: int
    llm_calls: Annotated[int, add]
    execution_trace: Annotated[list[dict[str, Any]], add]
    status: str


def initial_turn_state(
    query: str,
    *,
    customer_id: str | None = None,
    payment_id: str | None = None,
) -> dict[str, Any]:
    """Reset request-specific fields while letting MessagesState keep conversation history."""
    return {
        "original_query": query.strip(),
        "current_query": query.strip(),
        "customer_id": customer_id,
        "payment_id": payment_id,
        "intent": "unknown",
        "route": "",
        "retrieval_plan": [],
        "subquestions": [],
        "evidence": [],
        "tool_results": [],
        "selected_strategies": [],
        "attempted_calls": [],
        "evidence_grade": {},
        "grounding_grade": {},
        "answer_grade": {},
        "final_answer": "",
        "pending_action": None,
        "iteration": 0,
        "retrieval_attempts": 0,
        "generation_attempts": 0,
        "llm_calls": 0,
        "execution_trace": [],
        "status": "running",
    }
