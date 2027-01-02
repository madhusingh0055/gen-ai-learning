"""Unit tests for CloudDesk MCP resources and prompt templates."""

from __future__ import annotations

import pytest

from mcp_service.prompts.support_prompts import (
    explain_refund_policy_prompt,
    investigate_payment_prompt,
    troubleshoot_subscription_prompt,
)
from mcp_service.resources.policies import (
    get_refund_policy_resource,
    get_subscription_policy_resource,
)
from mcp_service.server import mcp


def test_policy_resources_non_empty() -> None:
    refunds = get_refund_policy_resource()
    subs = get_subscription_policy_resource()
    assert isinstance(refunds, str) and len(refunds.strip()) > 20
    assert isinstance(subs, str) and len(subs.strip()) > 20
    assert "refund" in refunds.lower()
    assert "subscription" in subs.lower()


def test_prompt_templates_and_validation() -> None:
    p1 = investigate_payment_prompt("cust_001")
    assert "cust_001" in p1
    assert "read-only" in p1.lower() or "write" in p1.lower()

    p2 = explain_refund_policy_prompt()
    assert "policy://refunds" in p2

    p3 = troubleshoot_subscription_prompt("cust_002")
    assert "cust_002" in p3
    assert "policy://subscriptions" in p3

    with pytest.raises(ValueError):
        investigate_payment_prompt("../bad")


def test_server_registers_resources_and_prompts() -> None:
    resource_uris = {str(r.uri) for r in mcp._resource_manager.list_resources()}
    assert resource_uris == {"policy://refunds", "policy://subscriptions"}

    prompt_names = {p.name for p in mcp._prompt_manager.list_prompts()}
    assert prompt_names == {
        "investigate_payment",
        "explain_refund_policy",
        "troubleshoot_subscription",
    }
