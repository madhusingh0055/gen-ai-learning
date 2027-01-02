"""Retrieval strategy router: LLM structured selection + deterministic baseline."""

from __future__ import annotations

import re
from typing import Any, Callable

from langgraph_service.agentic_rag.schemas import StrategyDecision
from rag_service.intelligent_rag.prompts import call_structured_judge

_ERROR_CODE_RE = re.compile(r"\b(ERR-\d+|PAY-\d+|PLAN-[A-Z]+|v\d+\.\d+\.\d+)\b", re.IGNORECASE)
_ID_RE = re.compile(r"\b(cust_\d+|pay_\d+|ref_\d+|tkt_\d+|c\d{3}|p\d{3}|r\d{3})\b", re.IGNORECASE)
_GREETING_RE = re.compile(r"^\s*(hi|hello|hey|thanks?|thank you|bye)[.!?\s]*$", re.IGNORECASE)
_WRITE_REQ_RE = re.compile(r"\b(create|submit|process|issue|approve|reject|delete|modify|update)\s+(a\s+|my\s+)?(refund|ticket|account|customer|payment)\b", re.IGNORECASE)
_POLICY_RE = re.compile(r"\b(refund|policy|billing|payment|charged|twice|duplicate|subscription|plan|upgrade|downgrade|cancel|password|login|2fa|sso|crash|error|uptime|sla|feature)\b", re.IGNORECASE)

STRATEGY_ROUTER_PROMPT = (
    "You are a CloudDesk retrieval strategy router. Choose ONE route "
    "(direct_response, basic_rag, advanced_rag, business_api, combined, clarification, out_of_scope) "
    "and ONE best read-only tool "
    "(semantic_search, keyword_search, bm25_search, hybrid_search, parent_document_search, "
    "sentence_window_search, multi_vector_search, reranked_search, get_customer_details, "
    "get_payment_history, get_payment_details, get_customer_refunds, get_refund_details, get_customer_tickets). "
    'Return ONLY JSON: {"route": "...", "selected_strategy": "...", "explanation": "..."}.'
)


def deterministic_strategy_route(
    query: str,
    *,
    customer_id: str | None = None,
    has_history: bool = False,
) -> dict[str, Any]:
    """Zero-LLM baseline matching query characteristics to retrieval strategy."""
    clean = query.strip()
    if not clean:
        raise ValueError("query cannot be empty.")
    low = clean.lower()

    if _GREETING_RE.match(clean):
        return {"route": "direct_response", "selected_strategy": "semantic_search", "explanation": "Greeting/pleasantry needs no retrieval.", "router_type": "deterministic"}
    has_id = bool(customer_id or _ID_RE.search(clean))
    has_policy = bool(_POLICY_RE.search(clean))
    if has_id and has_policy:
        return {"route": "combined", "selected_strategy": "hybrid_search", "explanation": "Needs both live customer records and company policy.", "router_type": "deterministic"}
    if has_id:
        strat = "get_refund_details" if "ref_" in low or re.search(r"\br\d{3}\b", low) else (
            "get_payment_details" if "pay_" in low or re.search(r"\bp\d{3}\b", low) else "get_payment_history"
        )
        return {"route": "business_api", "selected_strategy": strat, "explanation": "Customer/payment/refund ID lookup.", "router_type": "deterministic"}
    if len(clean.split()) <= 6 and re.search(r"\b(it|that|this|last)\b", low) and not has_history:
        return {"route": "clarification", "selected_strategy": "semantic_search", "explanation": "Ambiguous reference without customer/payment context.", "router_type": "deterministic"}
    if _ERROR_CODE_RE.search(clean):
        return {"route": "basic_rag", "selected_strategy": "bm25_search", "explanation": "Exact error code/identifier favors BM25.", "router_type": "deterministic"}
    if not has_policy and not _WRITE_REQ_RE.search(clean):
        return {"route": "out_of_scope", "selected_strategy": "semantic_search", "explanation": "Query is outside CloudDesk support domain.", "router_type": "deterministic"}
    if "exception" in low or "condition" in low or "compare" in low:
        return {"route": "advanced_rag", "selected_strategy": "parent_document_search", "explanation": "Exceptions/comparisons need full parent context.", "router_type": "deterministic"}
    if "twice" in low or "duplicate" in low or "and " in low:
        return {"route": "advanced_rag", "selected_strategy": "hybrid_search", "explanation": "Multi-aspect query favors hybrid retrieval.", "router_type": "deterministic"}
    return {"route": "basic_rag", "selected_strategy": "semantic_search", "explanation": "Straightforward natural-language policy question.", "router_type": "deterministic"}


def select_retrieval_strategy(
    query: str,
    *,
    customer_id: str | None = None,
    llm_fn: Callable[[str, str], tuple[str, dict[str, int] | None]] | None = None,
) -> dict[str, Any]:
    """LLM-based structured strategy selection with deterministic validation."""
    prompt = f"Query: {query.strip()}\nCustomer ID provided: {customer_id or 'none'}"
    decision = call_structured_judge(STRATEGY_ROUTER_PROMPT, prompt, StrategyDecision, llm_fn=llm_fn)
    return {**decision.model_dump(), "router_type": "llm"}


def is_write_action_request(query: str) -> bool:
    """Detect explicit requests to create/modify business records (routed to HITL)."""
    return bool(_WRITE_REQ_RE.search(query.strip()))
