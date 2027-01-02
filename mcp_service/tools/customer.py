"""Read-only Customer & Ticket MCP tools calling existing FastAPI endpoints."""

from __future__ import annotations

from typing import Any

import httpx

from mcp_service.config import backend_get, validate_identifier


def get_customer_details(customer_id: str, *, client: httpx.Client | None = None) -> dict[str, Any]:
    """Retrieve customer profile details from GET /customers/{customer_id}."""
    cid = validate_identifier(customer_id, "customer_id")
    res = backend_get(f"/customers/{cid}", client=client)
    if not res["ok"]:
        return {"error": res["error"], "status_code": res["status_code"], "customer_id": cid}
    return {"customer": res["data"]}


def get_customer_tickets(customer_id: str, *, client: httpx.Client | None = None) -> dict[str, Any]:
    """Retrieve support tickets for a customer from GET /customers/{customer_id}/tickets."""
    cid = validate_identifier(customer_id, "customer_id")
    res = backend_get(f"/customers/{cid}/tickets", client=client)
    if not res["ok"]:
        return {"error": res["error"], "status_code": res["status_code"], "customer_id": cid}
    tickets = res["data"] if isinstance(res["data"], list) else []
    return {"customer_id": cid, "count": len(tickets), "tickets": tickets}
