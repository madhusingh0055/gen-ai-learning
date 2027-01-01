"""Pydantic schemas for Human-in-the-Loop (HITL) proposals, approvals, and decisions."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

RiskLevel = Literal["read_only", "low_risk_write", "sensitive", "restricted", "unknown"]
ApprovalStatus = Literal[
    "pending",
    "approved",
    "rejected",
    "expired",
    "superseded",
    "executing",
    "executed",
    "failed",
    "reconciliation_required",
]
HumanDecisionType = Literal["approve", "reject", "edit", "escalate"]


class RefundToolArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer_id: str = Field(min_length=1)
    payment_id: str = Field(min_length=1)
    amount: float = Field(gt=0)
    reason: str = Field(min_length=1)


class CreateTicketToolArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer_id: str = Field(min_length=1)
    subject: str = Field(min_length=1)
    description: str = Field(min_length=1)
    category: Literal["billing", "technical", "account", "general"]
    priority: Literal["low", "medium", "high", "urgent"]


class UpdateTicketStatusArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticket_id: str = Field(min_length=1)
    status: Literal["open", "in_progress", "resolved", "closed"]


class UpdateRefundStatusArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    refund_id: str = Field(min_length=1)
    status: Literal["pending", "approved", "rejected", "processed"]


class ActionProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action_id: str
    proposal_version: int = Field(default=1, ge=1)
    tool_name: str
    arguments: dict[str, Any]
    argument_hash: str
    risk_level: RiskLevel
    requires_approval: bool
    explanation: str
    status: ApprovalStatus = "pending"
    thread_id: Optional[str] = None
    idempotency_key: str = ""


class HumanDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: HumanDecisionType
    reviewer_id: str = Field(default="local-reviewer", min_length=1)
    comment: Optional[str] = None
    edited_arguments: Optional[dict[str, Any]] = None
    proposal_version: Optional[int] = None
