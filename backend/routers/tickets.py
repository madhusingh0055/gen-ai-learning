"""Support ticket endpoints."""

from typing import Optional

from fastapi import APIRouter, Header, HTTPException

import database as db
from schemas import Ticket, TicketCategory, TicketCreate, TicketPriority, TicketStatus, TicketUpdate

router = APIRouter(prefix="/tickets", tags=["Tickets"])


@router.get("/by-operation/{idempotency_key}", response_model=Ticket)
def get_ticket_by_operation(idempotency_key: str) -> dict:
    """Reconcile a ticket outcome using its deterministic idempotency key."""
    record = db.find_record_by_idempotency_key("tickets", idempotency_key.strip())
    if record is None:
        raise HTTPException(
            status_code=404,
            detail=f"No ticket found for operation key '{idempotency_key}'.",
        )
    return record


@router.post("", response_model=Ticket, status_code=201)
def create_ticket(
    payload: TicketCreate,
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
) -> dict:
    """Create a new support ticket for an existing customer (atomic Idempotency-Key)."""
    subject = payload.subject.strip()
    description = payload.description.strip()
    if not subject or not description:
        raise HTTPException(
            status_code=400,
            detail="Ticket subject and description cannot be empty.",
        )

    clean_key = idempotency_key.strip() if idempotency_key else None
    req_hash = db.compute_request_hash(
        {
            "op": "create_ticket",
            "customer_id": payload.customer_id,
            "subject": subject,
            "description": description,
            "category": payload.category,
            "priority": payload.priority,
        }
    )

    with db.lock:
        if clean_key:
            existing_op = db.find_record_by_idempotency_key("tickets", clean_key)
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

        new_ticket = {
            "id": db.generate_id("tkt"),
            "customer_id": payload.customer_id,
            "subject": subject,
            "description": description,
            "category": payload.category,
            "priority": payload.priority,
            "status": "open",
            "created_at": db.current_timestamp(),
            "idempotency_key": clean_key,
            "request_hash": req_hash if clean_key else None,
            "operation_keys": {clean_key: req_hash} if clean_key else None,
        }
        return db.create_record("tickets", new_ticket)


@router.get("", response_model=list[Ticket])
def list_tickets(
    status: Optional[TicketStatus] = None,
    priority: Optional[TicketPriority] = None,
    category: Optional[TicketCategory] = None,
    customer_id: Optional[str] = None,
) -> list[dict]:
    """List support tickets with optional filters."""
    return db.filter_records(
        "tickets",
        status=status,
        priority=priority,
        category=category,
        customer_id=customer_id,
    )


@router.get("/{ticket_id}", response_model=Ticket)
def get_ticket(ticket_id: str) -> dict:
    """Get a single support ticket by ID."""
    ticket = db.get_record_by_id("tickets", ticket_id)
    if ticket is None:
        raise HTTPException(
            status_code=404,
            detail=f"Ticket '{ticket_id}' not found.",
        )
    return ticket


@router.patch("/{ticket_id}", response_model=Ticket)
def update_ticket(
    ticket_id: str,
    payload: TicketUpdate,
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
) -> dict:
    """Update one or more fields on a support ticket (atomic Idempotency-Key)."""
    updates = payload.model_dump(exclude_none=True)
    for field in ("subject", "description"):
        if field in updates:
            updates[field] = updates[field].strip()
            if not updates[field]:
                raise HTTPException(
                    status_code=400,
                    detail=f"Ticket {field} cannot be empty.",
                )

    if not updates:
        raise HTTPException(
            status_code=400,
            detail="No fields provided to update.",
        )

    clean_key = idempotency_key.strip() if idempotency_key else None
    req_hash = db.compute_request_hash({"op": "update_ticket", "ticket_id": ticket_id, **updates})

    with db.lock:
        if clean_key:
            existing_op = db.find_record_by_idempotency_key("tickets", clean_key)
            if existing_op is not None:
                op_keys = existing_op.get("operation_keys") or {}
                if op_keys.get(clean_key) != req_hash:
                    raise HTTPException(
                        status_code=409,
                        detail=f"Idempotency-Key '{clean_key}' reused with different payload.",
                    )
                return existing_op

        existing = db.get_record_by_id("tickets", ticket_id)
        if existing is None:
            raise HTTPException(
                status_code=404,
                detail=f"Ticket '{ticket_id}' not found.",
            )
        if clean_key:
            op_keys = dict(existing.get("operation_keys") or {})
            op_keys[clean_key] = req_hash
            updates["operation_keys"] = op_keys
        updated = db.update_record("tickets", ticket_id, updates)
        return updated
