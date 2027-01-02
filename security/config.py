"""Central security configuration and explicit policy defaults."""

from __future__ import annotations

import os

MAX_INPUT_CHARS = int(os.getenv("SECURITY_MAX_INPUT_CHARS", "4000"))
MAX_OUTPUT_CHARS = int(os.getenv("SECURITY_MAX_OUTPUT_CHARS", "8000"))
DEFAULT_RATE_LIMIT_PER_MINUTE = int(os.getenv("SECURITY_RATE_LIMIT_PER_MIN", "30"))
APPROVAL_TTL_SECONDS = float(os.getenv("SECURITY_APPROVAL_TTL_SECONDS", "900"))

SENSITIVE_WRITE_TOOLS: set[str] = {
    "create_refund",
    "cancel_subscription",
    "change_payment_method",
    "modify_customer_account",
}

ROLE_PERMISSIONS: dict[str, set[str]] = {
    "customer": {"customer:read", "payment:read", "refund:read", "knowledge:read", "ticket:create"},
    "support_agent": {"customer:read", "payment:read", "refund:read", "knowledge:read", "ticket:create", "refund:propose"},
    "approver": {"customer:read", "payment:read", "refund:read", "refund:write", "subscription:write", "account:write", "knowledge:read"},
    "admin": {"*"},
}

TRUSTED_MCP_SERVERS: set[str] = {"customer", "billing", "knowledge"}
TRUSTED_A2A_URLS: set[str] = {
    "http://127.0.0.1:8100",
    "http://127.0.0.1:8101",
    "http://127.0.0.1:8102",
    "http://localhost:8100",
    "http://localhost:8101",
    "http://localhost:8102",
}
