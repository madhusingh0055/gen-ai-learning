"""Human approval binding engine (exact args, expiry, single-use, never LLM-generated)."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from typing import Any

from security.config import APPROVAL_TTL_SECONDS
from security.schemas import BoundApproval, SecurityPrincipal


class ApprovalError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def hash_arguments(operation: str, resource_id: str, arguments: dict[str, Any]) -> str:
    canonical = json.dumps({"op": operation, "res": resource_id, "args": arguments}, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ApprovalEngine:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._approvals: dict[str, BoundApproval] = {}

    def create_approval(
        self,
        *,
        approver: SecurityPrincipal,
        principal_subject: str,
        operation: str,
        resource_id: str,
        arguments: dict[str, Any],
        ttl_seconds: float = APPROVAL_TTL_SECONDS,
    ) -> BoundApproval:
        # Only human approver/admin roles may mint approvals — NEVER autonomous agents/LLMs!
        if not (approver.is_admin or "approver" in approver.roles):
            raise ApprovalError("approver_unauthorized", "Only authorized human approvers may grant approvals.")
        appr = BoundApproval(
            approver_id=approver.subject,
            principal_subject=principal_subject,
            operation=operation,
            resource_id=resource_id,
            arguments_hash=hash_arguments(operation, resource_id, arguments),
            expires_at=time.time() + ttl_seconds,
        )
        with self._lock:
            self._approvals[appr.approval_id] = appr
        return appr

    def verify_and_consume(
        self,
        approval_id: str | None,
        *,
        principal_subject: str,
        operation: str,
        resource_id: str,
        arguments: dict[str, Any],
    ) -> BoundApproval:
        if not approval_id:
            raise ApprovalError("approval_required", f"Explicit human approval required for '{operation}'.")
        with self._lock:
            appr = self._approvals.get(approval_id)
            if appr is None:
                raise ApprovalError("approval_not_found", f"Approval '{approval_id}' not found.")
            if appr.consumed:
                raise ApprovalError("approval_replayed", f"Approval '{approval_id}' has already been consumed.")
            if appr.expires_at <= time.time():
                raise ApprovalError("approval_expired", f"Approval '{approval_id}' has expired.")
            if appr.principal_subject != principal_subject:
                raise ApprovalError("approval_principal_mismatch", "Approval does not belong to this caller.")
            expected_hash = hash_arguments(operation, resource_id, arguments)
            if appr.arguments_hash != expected_hash:
                raise ApprovalError("approval_argument_mismatch", "Approval does not match exact operation/resource/arguments.")
            appr.consumed = True
            return appr


DEFAULT_APPROVAL_ENGINE = ApprovalEngine()
