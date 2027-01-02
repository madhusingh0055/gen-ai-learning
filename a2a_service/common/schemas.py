"""Validated Pydantic artifact schemas for CloudDesk A2A investigations."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class BillingInvestigationArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer_id: str = Field(min_length=1)
    investigation_type: Literal["duplicate_payment", "payment_lookup", "payment_history"] = "duplicate_payment"
    duplicate_detected: bool = False
    payment_ids: list[str] = Field(default_factory=list)
    payment_count: int = 0
    evidence: list[str] = Field(default_factory=list)
    status: Literal["completed", "partial", "input_required", "error"] = "completed"
    note: str = ""


class RefundEvaluationArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer_id: str = Field(min_length=1)
    eligible: bool = False
    existing_refund_count: int = 0
    refund_ids: list[str] = Field(default_factory=list)
    policy_uri: str = "policy://refunds"
    policy_summary: str = ""
    requires_human_approval: bool = True
    executed_financial_refund: bool = False
    evidence: list[str] = Field(default_factory=list)
    note: str = ""


class PersistedA2ATask(BaseModel):
    task_id: str
    context_id: str
    agent_id: str
    status: str
    created_at: float
    updated_at: float
    input_ref: str = ""
    artifacts: list[dict] = Field(default_factory=list)
    error_info: str | None = None
