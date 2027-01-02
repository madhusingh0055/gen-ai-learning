"""Read-only Refund MCP tools (NO refund creation or approval tools here)."""

from __future__ import annotations

from typing import Any

import httpx

from mcp_service.config import backend_get, validate_identifier


def get_customer_refunds(customer_id: str, *, client: httpx.Client | None = None) -> dict[str, Any]:
    """Retrieve refunds for a customer from GET /customers/{customer_id}/refunds."""
    cid = validate_identifier(customer_id, "customer_id")
    res = backend_get(f"/customers/{cid}/refunds", client=client)
    if not res["ok"]:
        return {"error": res["error"], "status_code": res["status_code"], "customer_id": cid}
    refunds = res["data"] if isinstance(res["data"], list) else []
    return {"customer_id": cid, "count": len(refunds), "refunds": refunds}


def get_refund_details(
    customer_id: str,
    refund_id: str,
    *,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Retrieve one refund from GET /refunds/{refund_id} and verify customer ownership."""
    cid = validate_identifier(customer_id, "customer_id")
    rid = validate_identifier(refund_id, "refund_id")
    res = backend_get(f"/refunds/{rid}", client=client)
    if not res["ok"]:
        return {"error": res["error"], "status_code": res["status_code"], "refund_id": rid}
    refund = res["data"]
    if not isinstance(refund, dict) or refund.get("customer_id") != cid:
        return {
            "error": "Refund does not belong to the specified customer.",
            "status_code": 403,
            "customer_id": cid,
            "refund_id": rid,
        }
    return {"refund": refund}
