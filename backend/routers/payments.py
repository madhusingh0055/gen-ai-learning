"""Payment endpoints."""

from fastapi import APIRouter, HTTPException

import database as db
from schemas import Payment

router = APIRouter(prefix="/payments", tags=["Payments"])


@router.get("/{payment_id}", response_model=Payment)
def get_payment(payment_id: str) -> dict:
    """Get a single payment by ID."""
    payment = db.get_record_by_id("payments", payment_id)
    if payment is None:
        raise HTTPException(
            status_code=404,
            detail=f"Payment '{payment_id}' not found.",
        )
    return payment
