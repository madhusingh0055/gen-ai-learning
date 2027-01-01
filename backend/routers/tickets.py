"""Support ticket endpoints."""

from typing import Optional

from fastapi import APIRouter, HTTPException

import database as db
from schemas import Ticket, TicketCategory, TicketCreate, TicketPriority, TicketStatus, TicketUpdate

router = APIRouter(prefix="/tickets", tags=["Tickets"])


@router.post("", response_model=Ticket, status_code=201)
def create_ticket(payload: TicketCreate) -> dict:
    """Create a new support ticket for an existing customer."""
    customer = db.get_record_by_id("customers", payload.customer_id)
    if customer is None:
        raise HTTPException(
            status_code=404,
            detail=f"Customer '{payload.customer_id}' not found.",
        )

    new_ticket = {
        "id": db.generate_id("tkt"),
        "customer_id": payload.customer_id,
        "subject": payload.subject.strip(),
        "description": payload.description.strip(),
        "category": payload.category,
        "priority": payload.priority,
        "status": "open",
        "created_at": db.current_timestamp(),
    }
    if not new_ticket["subject"] or not new_ticket["description"]:
        raise HTTPException(
            status_code=400,
            detail="Ticket subject and description cannot be empty.",
        )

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
def update_ticket(ticket_id: str, payload: TicketUpdate) -> dict:
    """Update one or more fields on a support ticket."""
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

    updated = db.update_record("tickets", ticket_id, updates)
    if updated is None:
        raise HTTPException(
            status_code=404,
            detail=f"Ticket '{ticket_id}' not found.",
        )
    return updated
