"""Read-only Payment MCP tools with customer-level authorization checks."""

from __future__ import annotations

from typing import Any

import httpx

from mcp_service.config import backend_get, validate_identifier


def get_payment_history(customer_id: str, *, client: httpx.Client | None = None) -> dict[str, Any]:
    """Retrieve payment history from GET /customers/{customer_id}/payments."""
    cid = validate_identifier(customer_id, "customer_id")
    res = backend_get(f"/customers/{cid}/payments", client=client)
    if not res["ok"]:
        return {"error": res["error"], "status_code": res["status_code"], "customer_id": cid}
    payments = res["data"] if isinstance(res["data"], list) else []
    return {"customer_id": cid, "count": len(payments), "payments": payments}


def get_payment_details(
    customer_id: str,
    payment_id: str,
    *,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Retrieve a single payment from GET /payments/{payment_id} and verify ownership."""
    cid = validate_identifier(customer_id, "customer_id")
    pid = validate_identifier(payment_id, "payment_id")
    res = backend_get(f"/payments/{pid}", client=client)
    if not res["ok"]:
        return {"error": res["error"], "status_code": res["status_code"], "payment_id": pid}
    payment = res["data"]
    if not isinstance(payment, dict) or payment.get("customer_id") != cid:
        # Customer-level authorization guard: do not leak another customer's payment!
        return {
            "error": "Payment does not belong to the specified customer.",
            "status_code": 403,
            "customer_id": cid,
            "payment_id": pid,
        }
    return {"payment": payment}
