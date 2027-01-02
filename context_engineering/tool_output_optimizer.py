"""ToolOutputOptimizer compressing oversized MCP/API JSON payloads safely.

CRITICAL RULE:
- Compressed output is for LLM prompt efficiency ONLY.
- Never use compressed output as the authoritative source for financial or approval decisions!
"""

from __future__ import annotations

from typing import Any

from context_engineering.tokenizer import count_tokens

_NOISE_KEYS = {
    "internal_metadata",
    "debug_information",
    "debug",
    "unused_fields",
    "trace_blob",
    "raw_headers",
    "_internal",
}

_REQUIRED_PAYMENT_KEYS = ("payment_id", "id", "customer_id", "amount", "currency", "billing_period", "status", "created_at")
_REQUIRED_REFUND_KEYS = ("refund_id", "id", "customer_id", "payment_id", "amount", "reason", "status", "created_at")
_REQUIRED_CUSTOMER_KEYS = ("customer_id", "id", "name", "subscription_plan", "status")
_REQUIRED_TICKET_KEYS = ("ticket_id", "id", "customer_id", "subject", "category", "priority", "status", "created_at")


def _compact_dict(obj: dict[str, Any], *, keep_keys: tuple[str, ...] | None = None) -> dict[str, Any]:
    if keep_keys is not None:
        return {k: obj[k] for k in keep_keys if k in obj}
    return {
        k: v for k, v in obj.items()
        if k not in _NOISE_KEYS and v is not None and v != {} and v != []
    }


def optimize_tool_output(payload: Any, *, tool_name: str = "") -> dict[str, Any]:
    """Strip noise fields while preserving authorization, evidence & audit fields."""
    tokens_before = count_tokens(payload).tokens
    lower = tool_name.lower()

    if "payment" in lower:
        keys: tuple[str, ...] | None = _REQUIRED_PAYMENT_KEYS
    elif "refund" in lower:
        keys = _REQUIRED_REFUND_KEYS
    elif "customer" in lower:
        keys = _REQUIRED_CUSTOMER_KEYS
    elif "ticket" in lower:
        keys = _REQUIRED_TICKET_KEYS
    else:
        keys = None

    if isinstance(payload, dict):
        optimized: Any = _compact_dict(payload, keep_keys=keys)
        # Preserve explicit nested lists (e.g. {"payments": [...]})
        if not optimized and any(isinstance(v, list) for v in payload.values()):
            optimized = {
                k: ([_compact_dict(x, keep_keys=keys) if isinstance(x, dict) else x for x in v] if isinstance(v, list) else v)
                for k, v in payload.items()
                if k not in _NOISE_KEYS
            }
    elif isinstance(payload, list):
        optimized = [_compact_dict(x, keep_keys=keys) if isinstance(x, dict) else x for x in payload]
    else:
        optimized = payload

    tokens_after = count_tokens(optimized).tokens
    return {
        "tool_name": tool_name,
        "optimized": optimized,
        "tokens_before": tokens_before,
        "tokens_after": tokens_after,
        "tokens_saved": max(0, tokens_before - tokens_after),
        "authoritative": False,
        "note": "Prompt-optimized view only; always verify financial/approval decisions against the raw backend record.",
    }
