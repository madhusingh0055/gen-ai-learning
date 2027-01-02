"""Reusable MCP prompt templates (cannot override application security policies)."""

from __future__ import annotations

from mcp_service.config import validate_identifier


def investigate_payment_prompt(customer_id: str) -> str:
    cid = validate_identifier(customer_id, "customer_id")
    return (
        f"Investigate the payment history for customer {cid}. "
        "Use verified payment records only and explain any duplicate or failed transactions. "
        "Do not invent company policies or perform write actions."
    )


def explain_refund_policy_prompt() -> str:
    return (
        "Read the resource policy://refunds and explain CloudDesk refund eligibility, "
        "duplicate payment handling, exceptions, and expected processing timelines concisely."
    )


def troubleshoot_subscription_prompt(customer_id: str) -> str:
    cid = validate_identifier(customer_id, "customer_id")
    return (
        f"Review subscription status and open tickets for customer {cid}, "
        "cross-reference policy://subscriptions, and list concrete troubleshooting steps."
    )
