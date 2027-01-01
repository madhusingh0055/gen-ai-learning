"""Refund endpoints."""

from typing import Optional

from fastapi import APIRouter, Header, HTTPException

import database as db
from schemas import Refund, RefundCreate, RefundUpdate

router = APIRouter(prefix="/refunds", tags=["Refunds"])


@router.get("/by-operation/{idempotency_key}", response_model=Refund)
def get_refund_by_operation(idempotency_key: str) -> dict:
    """Reconcile a refund outcome using its deterministic idempotency key."""
    record = db.find_record_by_idempotency_key("refunds", idempotency_key.strip())
    if record is None:
        raise HTTPException(
            status_code=404,
            detail=f"No refund found for operation key '{idempotency_key}'.",
        )
    return record


@router.post("", response_model=Refund, status_code=201)
def create_refund(
    payload: RefundCreate,
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
) -> dict:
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

    clean_key = idempotency_key.strip() if idempotency_key else None
    req_hash = db.compute_request_hash(
        {
            "op": "create_refund",
            "customer_id": payload.customer_id,
            "payment_id": payload.payment_id,
            "amount": amount,
            "reason": reason,
        }
    )

    with db.lock:
        if clean_key:
            existing_op = db.find_record_by_idempotency_key("refunds", clean_key)
            if existing_op is not None:
                if existing_op.get("request_hash") != req_hash:
                    raise HTTPException(
                        status_code=409,
                        detail=f"Idempotency-Key '{clean_key}' was already used with different arguments.",
                    )
                return existing_op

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

        # Persist business mutation AND idempotency metadata in ONE atomic write.
        new_refund = {
            "id": db.generate_id("ref"),
            "customer_id": payload.customer_id,
            "payment_id": payload.payment_id,
            "amount": amount,
            "reason": reason,
            "status": "pending",
            "created_at": db.current_timestamp(),
            "idempotency_key": clean_key,
            "request_hash": req_hash if clean_key else None,
            "operation_keys": {clean_key: req_hash} if clean_key else None,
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
def update_refund(
    refund_id: str,
    payload: RefundUpdate,
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
) -> dict:
    """Update a refund's status or reason (supports atomic Idempotency-Key)."""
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

    clean_key = idempotency_key.strip() if idempotency_key else None
    req_hash = db.compute_request_hash({"op": "update_refund", "refund_id": refund_id, **updates})

    with db.lock:
        if clean_key:
            existing_op = db.find_record_by_idempotency_key("refunds", clean_key)
            if existing_op is not None:
                op_keys = existing_op.get("operation_keys") or {}
                if op_keys.get(clean_key) != req_hash:
                    raise HTTPException(
                        status_code=409,
                        detail=f"Idempotency-Key '{clean_key}' reused with different payload.",
                    )
                return existing_op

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

        if clean_key:
            op_keys = dict(existing.get("operation_keys") or {})
            op_keys[clean_key] = req_hash
            updates["operation_keys"] = op_keys
        updated = db.update_record("refunds", refund_id, updates)
        return updated
