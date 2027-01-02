"""Tool permission definitions and server-level allowlists."""

from __future__ import annotations

TOOL_PERMISSIONS: dict[str, list[str]] = {
    "say_hello": [],
    "get_customer_details": ["customer:read"],
    "get_customer_tickets": ["customer:read"],
    "investigate_customer_account": ["customer:read", "payment:read", "refund:read"],
    "get_payment_history": ["payment:read"],
    "get_payment_details": ["payment:read"],
    "get_customer_refunds": ["refund:read"],
    "get_refund_details": ["refund:read"],
    "investigate_payment_with_elicitation": ["payment:read"],
    "create_refund": ["refund:write"],  # Simulated approval-required operation only!
    "search_knowledge": ["knowledge:read"],
    "retrieve_policy": ["knowledge:read"],
    "search_troubleshooting_docs": ["knowledge:read"],
    "read_support_doc": ["knowledge:read"],
    "summarize_article_via_sampling": ["knowledge:read"],
    "trigger_resource_list_changed_demo": ["knowledge:read"],
}

READ_ONLY_TOOLS: set[str] = {
    name for name, scopes in TOOL_PERMISSIONS.items() if "refund:write" not in scopes
}

WRITE_APPROVAL_REQUIRED_TOOLS: set[str] = {"create_refund"}

SERVER_ALLOWED_TOOLS: dict[str, list[str]] = {
    "customer": [
        "get_customer_details",
        "get_customer_tickets",
        "investigate_customer_account",
        "investigate_payment_with_elicitation",
    ],
    "billing": [
        "get_payment_history",
        "get_payment_details",
        "get_customer_refunds",
        "get_refund_details",
        "create_refund",
    ],
    "knowledge": [
        "search_knowledge",
        "retrieve_policy",
        "search_troubleshooting_docs",
        "read_support_doc",
        "summarize_article_via_sampling",
        "trigger_resource_list_changed_demo",
    ],
}

AGENT_SERVER_ALLOWLISTS: dict[str, list[str]] = {
    "billing_agent": ["billing"],
    "account_agent": ["customer"],
    "knowledge_agent": ["knowledge"],
    "verification_agent": ["customer", "billing", "knowledge"],
    "supervisor": ["customer", "billing", "knowledge"],
}
