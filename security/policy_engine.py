"""Tool & operation policy mapping (least privilege)."""

from __future__ import annotations

from security.config import SENSITIVE_WRITE_TOOLS

TOOL_REQUIRED_PERMISSION: dict[str, str] = {
    "get_customer_details": "customer:read",
    "get_customer_tickets": "customer:read",
    "get_payment_history": "payment:read",
    "get_payment_details": "payment:read",
    "get_customer_refunds": "refund:read",
    "get_refund_details": "refund:read",
    "search_knowledge": "knowledge:read",
    "retrieve_policy": "knowledge:read",
    "create_refund": "refund:write",
    "cancel_subscription": "subscription:write",
    "change_payment_method": "payment:write",
    "modify_customer_account": "account:write",
}


def requires_human_approval(tool_name: str) -> bool:
    return tool_name in SENSITIVE_WRITE_TOOLS
