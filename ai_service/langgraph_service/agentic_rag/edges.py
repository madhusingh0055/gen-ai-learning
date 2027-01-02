"""Reusable conditional-edge helpers for Agentic RAG LangGraphs."""

from __future__ import annotations

from langgraph_service.agentic_rag.schemas import MAX_GENERATION_ATTEMPTS, MAX_RETRIEVAL_ATTEMPTS
from langgraph_service.agentic_rag.state import AgenticRAGState


def route_adaptive(state: AgenticRAGState) -> str:
    route = state.get("route", "basic_rag")
    if route in ("direct_response", "clarification", "out_of_scope", "basic_rag", "advanced_rag", "business_api", "combined"):
        return route
    return "basic_rag"


def route_corrective(state: AgenticRAGState) -> str:
    ev_grade = state.get("evidence_grade") or {}
    if ev_grade.get("sufficient"):
        return "generate"
    if int(state.get("retrieval_attempts", 0)) >= MAX_RETRIEVAL_ATTEMPTS:
        return "generate"
    return "correct"


def route_self_rag_after_eval(state: AgenticRAGState) -> str:
    grd = state.get("grounding_grade") or {}
    ans = state.get("answer_grade") or {}
    if grd.get("grounded") and ans.get("relevant") and ans.get("complete"):
        return "accept"
    if not grd.get("grounded") and int(state.get("generation_attempts", 0)) < MAX_GENERATION_ATTEMPTS:
        return "regenerate"
    if grd.get("grounded") and not ans.get("complete") and int(state.get("retrieval_attempts", 0)) < MAX_RETRIEVAL_ATTEMPTS:
        return "retrieve_more"
    return "abstain"
