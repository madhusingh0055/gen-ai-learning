"""Trusted Tool Security Gateway enforcing all 8 mandatory checks before execution."""

from __future__ import annotations

import threading
from typing import Any, Callable

from security.approval_engine import ApprovalEngine, ApprovalError, DEFAULT_APPROVAL_ENGINE
from security.audit import DEFAULT_SECURITY_AUDIT, SecurityAuditLog
from security.authorization import SecurityAuthorizationError, authorize_action
from security.input_validation import InputValidationError, validate_resource_id
from security.policy_engine import TOOL_REQUIRED_PERMISSION, requires_human_approval
from security.rate_limiter import DEFAULT_RATE_LIMITER, LocalRateLimiter, RateLimitExceeded
from security.schemas import SecurityPrincipal, ToolAuthRequest


class ToolSecurityGateway:
    def __init__(
        self,
        *,
        approval_engine: ApprovalEngine = DEFAULT_APPROVAL_ENGINE,
        rate_limiter: LocalRateLimiter = DEFAULT_RATE_LIMITER,
        audit_log: SecurityAuditLog = DEFAULT_SECURITY_AUDIT,
    ) -> None:
        self.approval_engine = approval_engine
        self.rate_limiter = rate_limiter
        self.audit_log = audit_log
        self._lock = threading.Lock()
        self._idempotency_results: dict[str, Any] = {}

    def authorize_and_execute(
        self,
        principal: SecurityPrincipal | None,
        req: ToolAuthRequest,
        executor: Callable[[dict[str, Any]], Any] | None = None,
    ) -> dict[str, Any]:
        # 1. Authentication
        if principal is None:
            self.audit_log.record(
                request_id=req.correlation_id, actor_identity="unauthenticated", agent_identity=req.agent_identity,
                action=req.tool_name, resource_ref=req.resource_id, decision="deny", error_category="unauthenticated",
            )
            return {"allowed": False, "status_code": 401, "error_code": "unauthenticated"}

        # 2. Tool allowlist check
        perm = TOOL_REQUIRED_PERMISSION.get(req.tool_name)
        if perm is None:
            self.audit_log.record(
                request_id=req.correlation_id, actor_identity=principal.subject, agent_identity=req.agent_identity,
                action=req.tool_name, resource_ref=req.resource_id, decision="deny", error_category="tool_not_allowed",
            )
            return {"allowed": False, "status_code": 403, "error_code": "tool_not_allowed"}

        # 3. Argument validation
        try:
            if req.resource_id:
                validate_resource_id(req.resource_id, "resource_id")
            if req.target_customer_id:
                validate_resource_id(req.target_customer_id, "customer_id")
        except InputValidationError as exc:
            self.audit_log.record(
                request_id=req.correlation_id, actor_identity=principal.subject, agent_identity=req.agent_identity,
                action=req.tool_name, resource_ref=req.resource_id, decision="deny", error_category=exc.code,
            )
            return {"allowed": False, "status_code": 400, "error_code": exc.code}

        # 4. Rate limiting
        try:
            self.rate_limiter.check(f"{principal.subject}:tool:{req.tool_name}")
        except RateLimitExceeded:
            return {"allowed": False, "status_code": 429, "error_code": "rate_limited"}

        # 5. RBAC + customer ownership authorization
        try:
            authorize_action(principal, permission=perm, target_customer_id=req.target_customer_id)
        except SecurityAuthorizationError as exc:
            self.audit_log.record(
                request_id=req.correlation_id, actor_identity=principal.subject, agent_identity=req.agent_identity,
                action=req.tool_name, resource_ref=req.resource_id, decision="deny", error_category=exc.code,
            )
            return {"allowed": False, "status_code": exc.status_code, "error_code": exc.code, "error": exc.message}

        # 6. Idempotency replay check for write operations
        if req.idempotency_key:
            with self._lock:
                if req.idempotency_key in self._idempotency_results:
                    return {"allowed": True, "replayed": True, "result": self._idempotency_results[req.idempotency_key]}

        # 7. Bound human approval gate for sensitive writes
        approval_ref = None
        if requires_human_approval(req.tool_name):
            try:
                appr = self.approval_engine.verify_and_consume(
                    req.approval_id,
                    principal_subject=principal.subject,
                    operation=req.tool_name,
                    resource_id=req.resource_id,
                    arguments=req.arguments,
                )
                approval_ref = appr.approval_id
            except ApprovalError as exc:
                self.audit_log.record(
                    request_id=req.correlation_id, actor_identity=principal.subject, agent_identity=req.agent_identity,
                    action=req.tool_name, resource_ref=req.resource_id, decision="approval_required", error_category=exc.code,
                )
                return {"allowed": False, "status_code": 403, "error_code": exc.code, "error": exc.message}

        # 8. Execute & audit
        result = executor(req.arguments) if executor is not None else {"status": "authorized"}
        if req.idempotency_key:
            with self._lock:
                self._idempotency_results[req.idempotency_key] = result
        self.audit_log.record(
            request_id=req.correlation_id, actor_identity=principal.subject, agent_identity=req.agent_identity,
            action=req.tool_name, resource_ref=req.resource_id, decision="allow", approval_ref=approval_ref, outcome="executed",
        )
        return {"allowed": True, "approval_ref": approval_ref, "result": result}
