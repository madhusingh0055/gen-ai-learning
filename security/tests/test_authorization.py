"""Deterministic authorization tests (ownership & RBAC)."""

from __future__ import annotations

import pytest

from security.authorization import SecurityAuthorizationError, authorize_action
from security.schemas import SecurityPrincipal


def test_ownership_and_role_permissions() -> None:
    alice = SecurityPrincipal(subject="alice", customer_id="cust_001", roles=["customer"])
    authorize_action(alice, permission="payment:read", target_customer_id="cust_001")

    with pytest.raises(SecurityAuthorizationError) as exc:
        authorize_action(alice, permission="payment:read", target_customer_id="cust_002")
    assert exc.value.code == "cross_customer_denied"

    with pytest.raises(SecurityAuthorizationError) as exc2:
        authorize_action(alice, permission="refund:write", target_customer_id="cust_001")
    assert exc2.value.code == "insufficient_permission"
