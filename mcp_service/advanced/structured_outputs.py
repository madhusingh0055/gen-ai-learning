"""Validated Pydantic structured outputs for MCP tools (with older-client compatibility)."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class CustomerRecord(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    name: str | None = None
    email: str | None = None
    subscription_plan: str | None = None
    status: str | None = None


class TicketRecord(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    customer_id: str
    subject: str | None = None
    description: str | None = None
    category: str | None = None
    priority: str | None = None
    status: str | None = None
    created_at: str | None = None


class PaymentRecord(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    payment_id: str = Field(alias="id")
    customer_id: str
    amount: float
    currency: str = "USD"
    billing_period: str | None = None
    status: str
    created_at: str | None = None


class RefundRecord(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    refund_id: str = Field(alias="id")
    customer_id: str
    payment_id: str
    amount: float
    reason: str | None = None
    status: str
    created_at: str | None = None


class KnowledgeHit(BaseModel):
    document_id: str
    title: str
    category: str = "general"
    snippet: str
    score: float
    untrusted_data: bool = True
    injection_warnings: list[str] = Field(default_factory=list)


class PolicyDocument(BaseModel):
    uri: str
    title: str
    content: str
    untrusted_data: bool = True
    injection_warnings: list[str] = Field(default_factory=list)


class CreateRefundSimulationResult(BaseModel):
    """Simulated approval-required result (never performs a real refund write)."""

    action: str = "create_refund"
    status: str = "approval_required"
    customer_id: str
    payment_id: str
    amount: float
    reason: str
    executed: bool = False
    message: str = (
        "Refund creation requires explicit human approval through the HITL workflow "
        "and was NOT executed by MCP."
    )


class InvestigationSummary(BaseModel):
    customer_id: str
    correlation_id: str
    status: str  # completed | cancelled | partial
    stages_completed: list[str] = Field(default_factory=list)
    customer: CustomerRecord | None = None
    payments: list[PaymentRecord] = Field(default_factory=list)
    refunds: list[RefundRecord] = Field(default_factory=list)
    tickets: list[TicketRecord] = Field(default_factory=list)
    duplicate_payment_groups: list[dict[str, Any]] = Field(default_factory=list)
    note: str = ""


class StructuredToolEnvelope(BaseModel):
    """Dual representation for FastMCP structuredContent + text fallback for older clients."""

    ok: bool = True
    server: str
    tool: str
    structured_data: dict[str, Any]
    text_fallback: str


def to_structured_envelope(server: str, tool: str, model: BaseModel) -> StructuredToolEnvelope:
    data = model.model_dump(mode="json")
    return StructuredToolEnvelope(
        ok=True,
        server=server,
        tool=tool,
        structured_data=data,
        text_fallback=json.dumps(data, ensure_ascii=False),
    )


def validate_payment_dict(raw: dict[str, Any]) -> PaymentRecord:
    return PaymentRecord.model_validate(raw)


def validate_refund_dict(raw: dict[str, Any]) -> RefundRecord:
    return RefundRecord.model_validate(raw)


def validate_customer_dict(raw: dict[str, Any]) -> CustomerRecord:
    return CustomerRecord.model_validate(raw)


def validate_ticket_dict(raw: dict[str, Any]) -> TicketRecord:
    return TicketRecord.model_validate(raw)
