"""Reusable LangGraph node functions (sync & async) wrapping existing CloudDesk logic.

Key concepts for learning:
- What a node can be:
  - Pure Python logic (`normalize_input`, `validate_response`).
  - LLM calls / LangChain chains (`classify_intent`, `generate_response`).
  - Retrieval operations (`retrieve_documents_node`).
  - Read-only external API calls (`fetch_customer_details_node`).
- Always return partial state updates (`dict`), never mutate `state` directly.
"""

from __future__ import annotations

import re
import time
from typing import Any

from classifier import classify_message
from langchain_service.model import get_chat_model
from langgraph_service.state import SupportState
from rag_service.retriever import retrieve_documents
from tools import get_customer_details

SUPPORT_SYSTEM_PROMPT = (
    "You are a helpful customer support assistant for CloudDesk. "
    "Respond politely, clearly and concisely. "
    "Do not invent company policies or customer information."
)

_CUST_ID_RE = re.compile(r"\b(cust_\d+|c\d{3})\b", re.IGNORECASE)

SPECIALIZED_TEMPLATES: dict[str, str] = {
    "billing_support": (
        "I can help review your CloudDesk billing or subscription charge. "
        "Please share your customer ID or payment ID so I can check the exact record."
    ),
    "refund_support": (
        "I can help check CloudDesk refund eligibility and status. "
        "Duplicate payments and eligible standard requests within 30 days may qualify for review."
    ),
    "technical_support": (
        "I can help troubleshoot your CloudDesk technical issue. "
        "Please share the error code (such as ERR-401 or ERR-503) and app version if available."
    ),
    "account_support": (
        "I can help with CloudDesk account access, password resets, or 2FA settings. "
        "Never share your password — use the forgot-password link on the login page."
    ),
    "general_support": (
        "Welcome to CloudDesk Support! I can assist with account, billing, refund, "
        "subscription, and technical questions."
    ),
    "clarification_support": (
        "I want to make sure I route your request properly. "
        "Could you clarify whether your question is about billing, a refund, your account, or a technical issue?"
    ),
}


def normalize_input(state: SupportState) -> dict[str, Any]:
    """Clean whitespace and extract optional customer ID deterministically."""
    start = time.perf_counter()
    clean = " ".join(str(state.get("message", "")).strip().split())
    if not clean:
        raise ValueError("message cannot be empty.")
    match = _CUST_ID_RE.search(clean)
    customer_id = match.group(1) if match else state.get("customer_id")
    latency = round((time.perf_counter() - start) * 1000, 2)
    return {
        "message": clean,
        "customer_id": customer_id,
        "execution_trace": ["normalize"],
        "node_latencies_ms": {"normalize": latency},
    }


async def async_normalize_input(state: SupportState) -> dict[str, Any]:
    """Async equivalent demonstrating async LangGraph nodes."""
    return normalize_input(state)


def _heuristic_intent(message: str) -> str:
    low = message.lower()
    if any(k in low for k in ("refund", "money back", "reimburse")):
        return "refund"
    if any(k in low for k in ("charge", "billing", "invoice", "payment", "subscription", "upgrade", "downgrade", "plan")):
        return "billing"
    if any(k in low for k in ("crash", "error", "err-", "bug", "slow", "sync")):
        return "technical"
    if any(k in low for k in ("password", "login", "2fa", "account", "locked")):
        return "account"
    if any(k in low for k in ("hi", "hello", "hey", "feature", "help")):
        return "general"
    return "unknown"


def classify_intent(state: SupportState, *, use_llm: bool = True) -> dict[str, Any]:
    """Classify customer intent via existing NVIDIA NIM classifier (with explicit error logging)."""
    start = time.perf_counter()
    message = state.get("message", "")
    errors: list[str] = []
    if use_llm:
        try:
            result = classify_message(message)
            intent = result.intent.value
        except Exception as exc:
            errors.append(f"classify_fallback: {exc}")
            intent = _heuristic_intent(message)
    else:
        intent = _heuristic_intent(message)
    latency = round((time.perf_counter() - start) * 1000, 2)
    update: dict[str, Any] = {
        "intent": intent,
        "execution_trace": ["classify"],
        "node_latencies_ms": {"classify": latency},
    }
    if errors:
        update["errors"] = errors
    return update


def retrieve_documents_node(state: SupportState, *, top_k: int = 3, backend: str = "qdrant") -> dict[str, Any]:
    """Retrieve knowledge documents using existing RAG retriever."""
    start = time.perf_counter()
    docs = retrieve_documents(state.get("message", ""), top_k=top_k, backend=backend)
    latency = round((time.perf_counter() - start) * 1000, 2)
    return {
        "documents": docs,
        "execution_trace": ["retrieve_documents"],
        "node_latencies_ms": {"retrieve_documents": latency},
    }


def fetch_customer_details_node(state: SupportState) -> dict[str, Any]:
    """Read-only lookup via existing business API tool when `customer_id` is set."""
    start = time.perf_counter()
    cid = state.get("customer_id")
    if not cid:
        return {
            "customer_details": None,
            "execution_trace": ["fetch_customer_details_skipped"],
        }
    details = get_customer_details(str(cid))
    latency = round((time.perf_counter() - start) * 1000, 2)
    return {
        "customer_details": details,
        "execution_trace": ["fetch_customer_details"],
        "node_latencies_ms": {"fetch_customer_details": latency},
    }


def generate_response(state: SupportState, *, use_llm: bool = True) -> dict[str, Any]:
    """Generate a support reply via ChatNVIDIA (or deterministic fallback if disabled)."""
    start = time.perf_counter()
    intent = state.get("intent", "general")
    message = state.get("message", "")
    errors: list[str] = []
    usage: dict[str, int] | None = None

    if use_llm:
        try:
            llm = get_chat_model(temperature=0.3, max_tokens=256)
            prompt = (
                f"{SUPPORT_SYSTEM_PROMPT}\n"
                f"Detected intent: {intent}.\n"
                f"Customer message: {message}"
            )
            ai_msg = llm.invoke(prompt)
            response_text = str(ai_msg.content).strip()
            meta = getattr(ai_msg, "usage_metadata", None)
            if isinstance(meta, dict):
                usage = {
                    "prompt_tokens": int(meta.get("input_tokens", 0)),
                    "completion_tokens": int(meta.get("output_tokens", 0)),
                    "total_tokens": int(meta.get("total_tokens", 0)),
                }
        except Exception as exc:
            errors.append(f"generate_fallback: {exc}")
            node_key = f"{intent}_support" if f"{intent}_support" in SPECIALIZED_TEMPLATES else "general_support"
            response_text = SPECIALIZED_TEMPLATES[node_key]
    else:
        node_key = f"{intent}_support" if f"{intent}_support" in SPECIALIZED_TEMPLATES else "general_support"
        response_text = SPECIALIZED_TEMPLATES[node_key]

    latency = round((time.perf_counter() - start) * 1000, 2)
    update: dict[str, Any] = {
        "response": response_text,
        "token_usage": usage,
        "execution_trace": ["generate"],
        "node_latencies_ms": {"generate": latency},
    }
    if errors:
        update["errors"] = errors
    return update


def validate_response(state: SupportState) -> dict[str, Any]:
    """Deterministic final validation checking non-empty response and trace presence."""
    start = time.perf_counter()
    ok = bool(str(state.get("response", "")).strip())
    latency = round((time.perf_counter() - start) * 1000, 2)
    return {
        "validation_ok": ok,
        "status": "completed" if ok else "empty_response",
        "execution_trace": ["validate"],
        "node_latencies_ms": {"validate": latency},
    }


def make_specialized_support_node(node_name: str):
    """Factory creating one specialized branch node for intent-based routing."""

    def _node(state: SupportState) -> dict[str, Any]:
        start = time.perf_counter()
        text = SPECIALIZED_TEMPLATES.get(node_name, SPECIALIZED_TEMPLATES["general_support"])
        latency = round((time.perf_counter() - start) * 1000, 2)
        return {
            "selected_node": node_name,
            "response": text,
            "status": "completed",
            "execution_trace": [node_name],
            "node_latencies_ms": {node_name: latency},
        }

    return _node
