"""Bound human approval engine tests (mismatch, replay, unauthorized approver)."""

from __future__ import annotations

import pytest

from security.approval_engine import ApprovalEngine, ApprovalError
from security.schemas import SecurityPrincipal


def test_approval_binding_mismatch_and_replay() -> None:
    eng = ApprovalEngine()
    customer = SecurityPrincipal(subject="alice", customer_id="cust_001", roles=["customer"])
    approver = SecurityPrincipal(subject="human_mgr", roles=["approver"])

    # Customers/LLMs cannot mint their own approvals
    with pytest.raises(ApprovalError) as exc0:
        eng.create_approval(approver=customer, principal_subject="alice", operation="create_refund", resource_id="pay_004", arguments={"amount": 49})
    assert exc0.value.code == "approver_unauthorized"

    appr = eng.create_approval(approver=approver, principal_subject="alice", operation="create_refund", resource_id="pay_004", arguments={"amount": 49})

    # Tampered argument rejected
    with pytest.raises(ApprovalError) as exc1:
        eng.verify_and_consume(appr.approval_id, principal_subject="alice", operation="create_refund", resource_id="pay_004", arguments={"amount": 9999})
    assert exc1.value.code == "approval_argument_mismatch"

    # Valid exact match consumes approval once
    eng.verify_and_consume(appr.approval_id, principal_subject="alice", operation="create_refund", resource_id="pay_004", arguments={"amount": 49})

    # Replay blocked
    with pytest.raises(ApprovalError) as exc2:
        eng.verify_and_consume(appr.approval_id, principal_subject="alice", operation="create_refund", resource_id="pay_004", arguments={"amount": 49})
    assert exc2.value.code == "approval_replayed"
