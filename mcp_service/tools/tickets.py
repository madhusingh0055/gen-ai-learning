"""Read-only Ticket MCP helper preserving backend ticket schema."""

from __future__ import annotations

from typing import Any

import httpx

from mcp_service.config import backend_get, validate_identifier


def get_ticket_details(
    customer_id: str,
    ticket_id: str,
    *,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Retrieve a single ticket from GET /tickets/{ticket_id} with ownership check."""
    cid = validate_identifier(customer_id, "customer_id")
    tid = validate_identifier(ticket_id, "ticket_id")
    res = backend_get(f"/tickets/{tid}", client=client)
    if not res["ok"]:
        return {"error": res["error"], "status_code": res["status_code"], "ticket_id": tid}
    ticket = res["data"]
    if not isinstance(ticket, dict) or ticket.get("customer_id") != cid:
        return {
            "error": "Ticket does not belong to the specified customer.",
            "status_code": 403,
            "customer_id": cid,
            "ticket_id": tid,
        }
    return {
        "ticket": {
            "id": ticket.get("id"),
            "customer_id": ticket.get("customer_id"),
            "status": ticket.get("status"),
            "category": ticket.get("category"),
            "priority": ticket.get("priority"),
            "subject": ticket.get("subject"),
            "description": ticket.get("description"),
            "created_at": ticket.get("created_at"),
        }
    }
