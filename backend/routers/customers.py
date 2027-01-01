"""Customer endpoints."""

from typing import Optional

from fastapi import APIRouter, HTTPException

import database as db
from schemas import Customer, CustomerStatus, Payment, Refund, SubscriptionPlan, Ticket

router = APIRouter(prefix="/customers", tags=["Customers"])


def _ensure_customer_exists(customer_id: str) -> dict:
    customer = db.get_record_by_id("customers", customer_id)
    if customer is None:
        raise HTTPException(
            status_code=404,
            detail=f"Customer '{customer_id}' not found.",
        )
    return customer


@router.get("", response_model=list[Customer])
def list_customers(
    status: Optional[CustomerStatus] = None,
    subscription_plan: Optional[SubscriptionPlan] = None,
) -> list[dict]:
    """List all customers, optionally filtered by status or plan."""
    return db.filter_records(
        "customers",
        status=status,
        subscription_plan=subscription_plan,
    )


@router.get("/{customer_id}", response_model=Customer)
def get_customer(customer_id: str) -> dict:
    """Get a single customer by ID."""
    return _ensure_customer_exists(customer_id)


@router.get("/{customer_id}/payments", response_model=list[Payment])
def get_customer_payments(customer_id: str) -> list[dict]:
    """Get all payments for a customer."""
    _ensure_customer_exists(customer_id)
    return db.filter_records("payments", customer_id=customer_id)


@router.get("/{customer_id}/refunds", response_model=list[Refund])
def get_customer_refunds(customer_id: str) -> list[dict]:
    """Get all refunds for a customer."""
    _ensure_customer_exists(customer_id)
    return db.filter_records("refunds", customer_id=customer_id)


@router.get("/{customer_id}/tickets", response_model=list[Ticket])
def get_customer_tickets(customer_id: str) -> list[dict]:
    """Get all support tickets for a customer."""
    _ensure_customer_exists(customer_id)
    return db.filter_records("tickets", customer_id=customer_id)
