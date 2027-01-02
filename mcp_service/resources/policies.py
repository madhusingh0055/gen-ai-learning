"""MCP Resources exposing synthetic CloudDesk policy context (read-only).

Tools vs. Resources:
- Tools execute actions / queries (callable by the LLM with arguments).
- Resources expose read-only reference context addressed by URI (e.g. `policy://refunds`).
"""

from __future__ import annotations

from pathlib import Path

KNOWLEDGE_DIR = Path(__file__).resolve().parent.parent.parent / "ai_service" / "rag_service" / "knowledge"


def _read_policy_file(filename: str, fallback: str) -> str:
    path = KNOWLEDGE_DIR / filename
    if path.exists():
        return path.read_text(encoding="utf-8")
    return fallback


def get_refund_policy_resource() -> str:
    """Return synthetic CloudDesk refund policy content."""
    return _read_policy_file(
        "billing_policy.md",
        "CloudDesk demo refund policy: Duplicate charges and eligible standard requests within 30 days may qualify for refund review.",
    )


def get_subscription_policy_resource() -> str:
    """Return synthetic CloudDesk subscription policy content."""
    return _read_policy_file(
        "subscription_policy.md",
        "CloudDesk demo subscription policy: Upgrades apply immediately with prorated billing; cancellations take effect next billing cycle.",
    )
