"""Pydantic schemas for request and response validation."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


SubscriptionPlan = Literal["free", "basic", "pro", "enterprise"]
CustomerStatus = Literal["active", "inactive"]
PaymentStatus = Literal["succeeded", "failed", "pending"]
RefundStatus = Literal["pending", "approved", "rejected", "processed"]
TicketCategory = Literal["billing", "technical", "account", "general"]
TicketPriority = Literal["low", "medium", "high", "urgent"]
TicketStatus = Literal["open", "in_progress", "resolved", "closed"]


class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    email: str
    subscription_plan: SubscriptionPlan
    status: CustomerStatus


class Payment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    customer_id: str
    amount: float = Field(gt=0)
    currency: str
    billing_period: str
    status: PaymentStatus
    created_at: str


class Refund(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    customer_id: str
    payment_id: str
    amount: float = Field(gt=0)
    reason: str
    status: RefundStatus
    created_at: str
    idempotency_key: Optional[str] = None
    request_hash: Optional[str] = None
    operation_keys: Optional[dict[str, str]] = None


class RefundCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer_id: str = Field(min_length=1)
    payment_id: str = Field(min_length=1)
    amount: float = Field(gt=0)
    reason: str = Field(min_length=1)


class RefundUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Optional[RefundStatus] = None
    reason: Optional[str] = Field(default=None, min_length=1)


class Ticket(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    customer_id: str
    subject: str
    description: str
    category: TicketCategory
    priority: TicketPriority
    status: TicketStatus
    created_at: str
    idempotency_key: Optional[str] = None
    request_hash: Optional[str] = None
    operation_keys: Optional[dict[str, str]] = None


class TicketCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer_id: str = Field(min_length=1)
    subject: str = Field(min_length=1)
    description: str = Field(min_length=1)
    category: TicketCategory
    priority: TicketPriority = "medium"


class TicketUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subject: Optional[str] = Field(default=None, min_length=1)
    description: Optional[str] = Field(default=None, min_length=1)
    category: Optional[TicketCategory] = None
    priority: Optional[TicketPriority] = None
    status: Optional[TicketStatus] = None
