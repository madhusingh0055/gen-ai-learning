"""Routing functions for LangGraph conditional edges.

Key concepts for learning:
- Normal edge (`add_edge`): always transitions from node A -> node B.
- Conditional edge (`add_conditional_edges`): calls a Python routing function
  on the current state and jumps to the mapped destination node.
"""

from __future__ import annotations

from langgraph_service.state import SupportState

INTENT_ROUTE_MAP: dict[str, str] = {
    "billing": "billing_support",
    "refund": "refund_support",
    "technical": "technical_support",
    "account": "account_support",
    "general": "general_support",
    "subscription": "billing_support",
    "unknown": "clarification_support",
}


def route_intent(state: SupportState) -> str:
    """Return the normalized intent key used by `add_conditional_edges`."""
    intent = str(state.get("intent") or "unknown").strip().lower()
    if intent in INTENT_ROUTE_MAP:
        return intent
    return "unknown"


def should_fetch_customer(state: SupportState) -> str:
    """Optional routing helper: fetch customer details only when ID is present."""
    return "fetch_customer" if state.get("customer_id") else "skip_customer"
