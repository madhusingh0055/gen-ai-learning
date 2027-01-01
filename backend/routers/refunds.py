"""Refund endpoints."""

from fastapi import APIRouter, HTTPException

import database as db
from schemas import Refund, RefundCreate, RefundUpdate

router = APIRouter(prefix="/refunds", tags=["Refunds"])


@router.post("", response_model=Refund, status_code=201)
def create_refund(payload: RefundCreate) -> dict:
    """Create a refund request after validating customer, payment, duplicates, and amount."""
    reason = payload.reason.strip()
    if not reason:
        raise HTTPException(
            status_code=400,
            detail="Refund reason cannot be empty.",
        )

    amount = round(payload.amount, 2)
    if amount <= 0:
        raise HTTPException(
            status_code=400,
            detail="Refund amount must be greater than zero.",
        )

    with db.lock:
        customer = db.get_record_by_id("customers", payload.customer_id)
        if customer is None:
            raise HTTPException(
                status_code=404,
                detail=f"Customer '{payload.customer_id}' not found.",
            )

        payment = db.get_record_by_id("payments", payload.payment_id)
        if payment is None:
            raise HTTPException(
                status_code=404,
                detail=f"Payment '{payload.payment_id}' not found.",
            )

        if payment["customer_id"] != payload.customer_id:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Payment '{payload.payment_id}' does not belong to "
                    f"customer '{payload.customer_id}'."
                ),
            )

        if payment["status"] != "succeeded":
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Cannot refund payment '{payload.payment_id}' "
                    f"with status '{payment['status']}'."
                ),
            )

        if amount > payment["amount"]:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Refund amount ({amount:.2f}) exceeds payment amount "
                    f"({payment['amount']:.2f})."
                ),
            )

        existing_refunds = db.filter_records("refunds", payment_id=payload.payment_id)
        active_refunds = [r for r in existing_refunds if r["status"] != "rejected"]
        if active_refunds:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"A refund request already exists for payment "
                    f"'{payload.payment_id}' (ID: {active_refunds[0]['id']})."
                ),
            )

        new_refund = {
            "id": db.generate_id("ref"),
            "customer_id": payload.customer_id,
            "payment_id": payload.payment_id,
            "amount": amount,
            "reason": payload.reason.strip(),
            "status": "pending",
            "created_at": db.current_timestamp(),
        }
        return db.create_record("refunds", new_refund)


@router.get("/{refund_id}", response_model=Refund)
def get_refund(refund_id: str) -> dict:
    """Get a single refund by ID."""
    refund = db.get_record_by_id("refunds", refund_id)
    if refund is None:
        raise HTTPException(
            status_code=404,
            detail=f"Refund '{refund_id}' not found.",
        )
    return refund


@router.patch("/{refund_id}", response_model=Refund)
def update_refund(refund_id: str, payload: RefundUpdate) -> dict:
    """Update a refund's status or reason."""
    updates = payload.model_dump(exclude_none=True)
    if "reason" in updates:
        updates["reason"] = updates["reason"].strip()
        if not updates["reason"]:
            raise HTTPException(
                status_code=400,
                detail="Refund reason cannot be empty.",
            )

    if not updates:
        raise HTTPException(
            status_code=400,
            detail="No fields provided to update.",
        )

    with db.lock:
        existing = db.get_record_by_id("refunds", refund_id)
        if existing is None:
            raise HTTPException(
                status_code=404,
                detail=f"Refund '{refund_id}' not found.",
            )

        new_status = updates.get("status")
        if (
            new_status is not None
            and existing["status"] == "rejected"
            and new_status != "rejected"
        ):
            others = [
                r
                for r in db.filter_records("refunds", payment_id=existing["payment_id"])
                if r["id"] != refund_id and r["status"] != "rejected"
            ]
            if others:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"Another active refund ({others[0]['id']}) already exists "
                        f"for payment '{existing['payment_id']}'."
                    ),
                )

        updated = db.update_record("refunds", refund_id, updates)
        return updated
