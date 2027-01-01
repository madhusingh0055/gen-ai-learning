"""Intelligent query router (LLM structured routing + deterministic baseline).

Key concepts for learning:
- Why route queries?
  - Greetings ("Hello") shouldn't waste vector DB + reranker latency.
  - Complex comparative questions deserve query decomposition & hybrid search.
  - Customer-specific lookups ("refund status for R001") belong in the read-only
    business API, NOT static policy docs.
- Comparing LLM routing vs. deterministic baseline:
  - Deterministic rules are instant and free (0 LLM calls) but brittle on phrasing.
  - LLM routing handles nuance & complexity better at the cost of 1 LLM call.
"""

from __future__ import annotations

import re
from typing import Any, Callable

from rag_service.intelligent_rag.prompts import ROUTER_SYSTEM_PROMPT, call_structured_judge
from rag_service.intelligent_rag.schemas import RouteDecision
from rag_service.intelligent_rag.state import BudgetTracker

_GREETING_RE = re.compile(
    r"^\s*(hi|hello|hey|good\s+(morning|afternoon|evening)|thanks?(?:\s+you)?(?:\s+for\s+[\w\s]+)?|thank\s+you(?:\s+for\s+[\w\s]+)?|bye)\b[.!?\s]*$",
    re.IGNORECASE,
)
_ENTITY_ID_RE = re.compile(r"\b(cust_\d+|pay_\d+|ref_\d+|tkt_\d+|c\d{3}|p\d{3}|r\d{3})\b", re.IGNORECASE)
_COMPLEX_RE = re.compile(r"\b(compare|exceptions?|difference|across|both|and\s+also|multiple|versus|vs\.?)\b", re.IGNORECASE)
_AMBIGUOUS_PRONOUN_RE = re.compile(r"\b(it|that|this|those|them)\b", re.IGNORECASE)
_POLICY_RE = re.compile(
    r"\b(refund|billing|payment|charged|invoice|subscription|plan|cancel|upgrade|downgrade|password|login|2fa|sso|crash|error|err-\d+|pay-\d+|clouddesk|account|feature|policy|sla|uptime)\b",
    re.IGNORECASE,
)


def deterministic_route_query(
    query: str,
    *,
    chat_history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Fast zero-LLM heuristic routing baseline for comparison with `route_query()`."""
    clean = query.strip()
    if not clean:
        raise ValueError("Query cannot be empty.")

    if _GREETING_RE.match(clean):
        return {
            "route": "direct_response",
            "complexity": "low",
            "requires_retrieval": False,
            "explanation": "Matched greeting/pleasantry rule.",
            "router_type": "deterministic",
        }
    if _ENTITY_ID_RE.search(clean):
        return {
            "route": "business_api",
            "complexity": "medium",
            "requires_retrieval": False,
            "explanation": "Matched customer/payment/refund/ticket identifier.",
            "router_type": "deterministic",
        }
    if len(clean.split()) <= 6 and _AMBIGUOUS_PRONOUN_RE.search(clean) and not chat_history:
        return {
            "route": "clarification",
            "complexity": "low",
            "requires_retrieval": False,
            "explanation": "Short query uses unresolved pronoun without conversation history.",
            "router_type": "deterministic",
        }
    if not _POLICY_RE.search(clean):
        return {
            "route": "out_of_scope",
            "complexity": "low",
            "requires_retrieval": False,
            "explanation": "No CloudDesk support domain keywords matched.",
            "router_type": "deterministic",
        }
    if _COMPLEX_RE.search(clean) or clean.count("?") >= 2 or len(clean.split()) >= 18:
        return {
            "route": "advanced_rag",
            "complexity": "high",
            "requires_retrieval": True,
            "explanation": "Detected comparative, multi-part, or exception-heavy wording.",
            "router_type": "deterministic",
        }
    return {
        "route": "basic_rag",
        "complexity": "low",
        "requires_retrieval": True,
        "explanation": "Single-topic CloudDesk policy/support query.",
        "router_type": "deterministic",
    }


def route_query(
    query: str,
    *,
    chat_history: list[dict[str, str]] | None = None,
    budget: BudgetTracker | None = None,
    llm_fn: Callable[[str, str], tuple[str, dict[str, int] | None]] | None = None,
) -> dict[str, Any]:
    """LLM-based structured query routing using Pydantic validation."""
    clean = query.strip()
    if not clean:
        raise ValueError("Query cannot be empty.")

    history_snippet = ""
    if chat_history:
        tail = chat_history[-4:]
        history_snippet = "Recent conversation:\n" + "\n".join(
            f"{m.get('role', 'user')}: {m.get('content', '')[:200]}" for m in tail
        ) + "\n\n"
    user_content = f"{history_snippet}User query: {clean}"
    decision = call_structured_judge(
        ROUTER_SYSTEM_PROMPT,
        user_content,
        RouteDecision,
        budget=budget,
        llm_fn=llm_fn,
    )
    return {**decision.model_dump(), "router_type": "llm"}
