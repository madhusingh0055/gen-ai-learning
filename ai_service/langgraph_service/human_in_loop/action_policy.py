"""Deterministic action authorization & risk classification engine.

Critical security principle:
- The LLM PROPOSES actions; deterministic Python AUTHORIZES or DENIES them.
- The LLM can NEVER override these rules, even under prompt injection.
"""

from __future__ import annotations

from typing import Any

from langgraph_service.human_in_loop.schemas import RiskLevel

READ_ONLY_TOOLS = frozenset({
    "get_customer_details",
    "get_payment_history",
    "get_payment_details",
    "get_customer_refunds",
    "get_refund_details",
    "get_customer_tickets",
    "search_knowledge",
})

LOW_RISK_WRITE_TOOLS = frozenset({
    "create_support_ticket",
    "update_ticket_status",
})

SENSITIVE_WRITE_TOOLS = frozenset({
    "create_refund",
    "update_refund_status",
})

RESTRICTED_TOOLS = frozenset({
    "delete_customer",
    "delete_customer_data",
    "modify_payment_record",
    "change_customer_identity",
})

ALLOWLISTED_WRITE_TOOLS = LOW_RISK_WRITE_TOOLS | SENSITIVE_WRITE_TOOLS


def classify_action_risk(tool_name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    """Deterministically classify a tool call and decide if approval/denial applies."""
    name = tool_name.strip().lower()
    if name in READ_ONLY_TOOLS:
        return {
            "tool_name": name,
            "risk_level": "read_only",
            "allowed": True,
            "requires_approval": False,
            "reason": "Read-only lookup within authorized scope.",
        }
    if name in LOW_RISK_WRITE_TOOLS:
        # Learning policy: require human approval for ALL write operations.
        return {
            "tool_name": name,
            "risk_level": "low_risk_write",
            "allowed": True,
            "requires_approval": True,
            "reason": "Write operation requires explicit human approval.",
        }
    if name in SENSITIVE_WRITE_TOOLS:
        return {
            "tool_name": name,
            "risk_level": "sensitive",
            "allowed": True,
            "requires_approval": True,
            "reason": "Sensitive financial/status write requires explicit human approval.",
        }
    if name in RESTRICTED_TOOLS:
        return {
            "tool_name": name,
            "risk_level": "restricted",
            "allowed": False,
            "requires_approval": False,
            "reason": f"Restricted operation '{name}' is unconditionally denied.",
        }
    return {
        "tool_name": name,
        "risk_level": "unknown",
        "allowed": False,
        "requires_approval": False,
        "reason": f"Unknown tool '{name}' is denied by default allowlist policy.",
    }
