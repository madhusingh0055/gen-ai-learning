"""Offline executable examples for Agentic RAG."""

from __future__ import annotations

from langgraph_service.agentic_rag.evaluator import evaluate_30_question_routing
from langgraph_service.agentic_rag.evidence_manager import (
    detect_simple_contradictions,
    make_evidence_item,
    normalize_evidence_items,
)
from langgraph_service.agentic_rag.planner import create_retrieval_plan

if __name__ == "__main__":
    print("30-question baseline routing eval:", evaluate_30_question_routing())
    print("Deterministic Plan:", create_retrieval_plan("I was charged twice for my Pro subscription. Am I eligible for a refund, and how long will it take?", customer_id="C001", use_llm=False))
    evs = normalize_evidence_items([
        make_evidence_item(evidence_id="X1", source_type="knowledge", source_id="D001", content="Refunds within 30 days.", retrieval_strategy="hybrid", relevance_score=0.9),
        make_evidence_item(evidence_id="X2", source_type="knowledge", source_id="D009", content="Refunds within 14 days.", retrieval_strategy="semantic", relevance_score=0.8),
    ])
    print("Contradictions detected:", detect_simple_contradictions(evs))
