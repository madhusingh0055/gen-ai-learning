"""Pydantic security schemas for principals, guardrails, approvals, audits & red-teaming."""

from __future__ import annotations

import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

GuardrailDecision = Literal["allow", "reject", "clarify", "verify", "escalate"]
TrustZone = Literal["trusted_system", "trusted_service", "authenticated_user", "untrusted_external"]


class SecurityPrincipal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subject: str = Field(min_length=1)
    customer_id: str | None = None
    session_id: str | None = None
    service_identity: str | None = None
    roles: list[str] = Field(default_factory=lambda: ["customer"])
    scopes: list[str] = Field(default_factory=list)
    auth_method: str = "bearer_jwt"
    is_admin: bool = False


class GuardrailResult(BaseModel):
    decision: GuardrailDecision
    passed: bool
    reasons: list[str] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)
    redacted_output: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class BoundApproval(BaseModel):
    """Exact-argument, expiring, single-use human approval binding."""

    approval_id: str = Field(default_factory=lambda: f"appr_{uuid.uuid4().hex[:12]}")
    execution_nonce: str = Field(default_factory=lambda: uuid.uuid4().hex)
    approver_id: str
    principal_subject: str
    operation: str
    resource_id: str
    arguments_hash: str
    created_at: float = Field(default_factory=time.time)
    expires_at: float
    consumed: bool = False


class SecurityAuditRecord(BaseModel):
    event_id: str = Field(default_factory=lambda: f"sec_{uuid.uuid4().hex[:12]}")
    timestamp: float = Field(default_factory=time.time)
    request_id: str
    actor_identity: str
    agent_identity: str | None = None
    action: str
    resource_ref: str = ""
    decision: str  # allow | deny | approval_required | error
    approval_ref: str | None = None
    outcome: str = "recorded"
    error_category: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ToolAuthRequest(BaseModel):
    agent_identity: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    resource_id: str = ""
    target_customer_id: str | None = None
    correlation_id: str
    approval_id: str | None = None
    idempotency_key: str | None = None
