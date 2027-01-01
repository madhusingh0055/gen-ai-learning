"""Independently executable offline learning examples for Intelligent RAG.

Run directly:
    python -m rag_service.intelligent_rag.examples
"""

from __future__ import annotations

from rag_service.intelligent_rag.evaluator import (
    MANUALLY_LABELED_ROUTING_SET,
    evaluate_hallucination_detection,
    evaluate_routing,
)
from rag_service.intelligent_rag.hallucination_grader import validate_citations_deterministic
from rag_service.intelligent_rag.router import deterministic_route_query
from rag_service.intelligent_rag.state import RAGState


def demo_deterministic_routing() -> dict:
    preds = [
        {
            "query": row["query"],
            "expected_route": row["expected_route"],
            "predicted_route": deterministic_route_query(row["query"])["route"],
        }
        for row in MANUALLY_LABELED_ROUTING_SET
    ]
    return evaluate_routing(preds)


def demo_citation_validator() -> dict:
    docs = [{"document_id": "D001", "content": "Refunds within 30 days."}]
    answer = "Standard refunds apply within 30 days [D001]. Enterprise gets 90 days [D999]."
    return validate_citations_deterministic(answer, docs)


def demo_grader_mistakes() -> dict:
    """Illustrate false accepts (missed hallucination) and false rejects (too strict)."""
    rows = [
        {"true_hallucination": True, "predicted_hallucination": True},   # TP
        {"true_hallucination": True, "predicted_hallucination": False},  # FN (false accept)
        {"true_hallucination": False, "predicted_hallucination": True},  # FP (false reject)
        {"true_hallucination": False, "predicted_hallucination": False}, # TN
    ]
    return evaluate_hallucination_detection(rows)


def demo_state_loop_guard() -> dict:
    state = RAGState(original_query="Refund policy", current_query="Refund policy")
    first = state.register_query("Refund policy")
    duplicate = state.register_query("  refund   policy ")
    return {"first_allowed": first, "duplicate_allowed": duplicate, "seen": state.seen_queries}


def architecture_comparison_table() -> list[dict[str, str]]:
    return [
        {"capability": "Basic RAG", "retrieval": "Always", "routing": "No", "doc_grading": "No", "correction": "No", "answer_verification": "No"},
        {"capability": "Adaptive RAG", "retrieval": "Conditional", "routing": "Yes", "doc_grading": "Optional", "correction": "Optional", "answer_verification": "Optional"},
        {"capability": "CRAG-inspired", "retrieval": "Always", "routing": "Optional", "doc_grading": "Yes", "correction": "Retrieval", "answer_verification": "Optional"},
        {"capability": "Self-RAG-inspired", "retrieval": "Conditional", "routing": "Optional", "doc_grading": "Yes", "correction": "Retrieval + Gen", "answer_verification": "Yes"},
    ]


if __name__ == "__main__":
    print("Deterministic Routing Baseline:", demo_deterministic_routing())
    print("Deterministic Citation Check:", demo_citation_validator())
    print("Grader Mistake Metrics:", demo_grader_mistakes())
    print("Loop Guard Demo:", demo_state_loop_guard())
    print("Architecture Matrix:")
    for row in architecture_comparison_table():
        print(" ", row)
