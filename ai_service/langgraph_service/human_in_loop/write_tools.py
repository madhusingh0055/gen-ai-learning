"""Controlled business write tools (HTTPX + Pydantic + Idempotency-Key).

Security rules:
- NEVER expose these tools directly to the autonomous agent.
- They are executed ONLY from the HITL safe execution node after deterministic
  approval, version, hash, expiration, and policy validation succeed.
- Timeout reconciliation: on timeout, query `/by-operation/{idempotency_key}`
  before claiming failure or retrying!
"""

from __future__ import annotations

from typing import Any

import httpx
from pydantic import BaseModel

import config
from langgraph_service.human_in_loop.schemas import (
    CreateTicketToolArgs,
    RefundToolArgs,
    UpdateRefundStatusArgs,
    UpdateTicketStatusArgs,
)

WRITE_ARG_SCHEMAS: dict[str, type[BaseModel]] = {
    "create_refund": RefundToolArgs,
    "create_support_ticket": CreateTicketToolArgs,
    "update_ticket_status": UpdateTicketStatusArgs,
    "update_refund_status": UpdateRefundStatusArgs,
}


def validate_tool_arguments(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Validate tool arguments strictly against the allowlisted Pydantic schema."""
    schema = WRITE_ARG_SCHEMAS.get(tool_name)
    if schema is None:
        raise ValueError(f"Tool '{tool_name}' is not an allowlisted write tool.")
    return schema.model_validate(arguments).model_dump()


def _headers(idempotency_key: str | None) -> dict[str, str]:
    return {"Idempotency-Key": idempotency_key} if idempotency_key else {}


def _base_url() -> str:
    return config.BUSINESS_API_URL.rstrip("/")


def reconcile_operation(tool_name: str, idempotency_key: str, *, client: httpx.Client | None = None) -> dict[str, Any] | None:
    """Query the backend by operation key after an uncertain timeout."""
    resource = "refunds" if "refund" in tool_name else "tickets"
    url = f"{_base_url()}/{resource}/by-operation/{idempotency_key}"
    own = client is None
    http = client or httpx.Client(timeout=10.0)
    try:
        resp = http.get(url)
        if resp.status_code == 200:
            return resp.json()
        return None
    except Exception:
        return None
    finally:
        if own:
            http.close()


def _send_write(
    method: str,
    path: str,
    body: dict[str, Any],
    *,
    tool_name: str,
    idempotency_key: str | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    url = f"{_base_url()}{path}"
    own = client is None
    http = client or httpx.Client(timeout=10.0)
    try:
        resp = http.request(method, url, json=body, headers=_headers(idempotency_key))
        if resp.status_code >= 400:
            return {
                "ok": False,
                "status_code": resp.status_code,
                "error": resp.text[:300],
                "reconciliation_required": False,
            }
        return {"ok": True, "status_code": resp.status_code, "data": resp.json()}
    except httpx.TimeoutException as exc:
        if idempotency_key:
            found = reconcile_operation(tool_name, idempotency_key, client=http)
            if found is not None:
                return {"ok": True, "reconciled": True, "data": found}
        return {
            "ok": False,
            "error": f"Backend timeout (outcome uncertain): {exc}",
            "reconciliation_required": True,
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc), "reconciliation_required": False}
    finally:
        if own:
            http.close()


def create_refund(
    customer_id: str,
    payment_id: str,
    amount: float,
    reason: str,
    *,
    idempotency_key: str | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    validated = RefundToolArgs(
        customer_id=customer_id, payment_id=payment_id, amount=amount, reason=reason
    ).model_dump()
    return _send_write(
        "POST", "/refunds", validated, tool_name="create_refund", idempotency_key=idempotency_key, client=client
    )


def create_support_ticket(
    customer_id: str,
    subject: str,
    description: str,
    category: str,
    priority: str,
    *,
    idempotency_key: str | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    validated = CreateTicketToolArgs(
        customer_id=customer_id,
        subject=subject,
        description=description,
        category=category,  # type: ignore[arg-type]
        priority=priority,  # type: ignore[arg-type]
    ).model_dump()
    return _send_write(
        "POST", "/tickets", validated, tool_name="create_support_ticket", idempotency_key=idempotency_key, client=client
    )


def update_ticket_status(
    ticket_id: str,
    status: str,
    *,
    idempotency_key: str | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    validated = UpdateTicketStatusArgs(ticket_id=ticket_id, status=status).model_dump()  # type: ignore[arg-type]
    return _send_write(
        "PATCH",
        f"/tickets/{validated['ticket_id']}",
        {"status": validated["status"]},
        tool_name="update_ticket_status",
        idempotency_key=idempotency_key,
        client=client,
    )


def update_refund_status(
    refund_id: str,
    status: str,
    *,
    idempotency_key: str | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    validated = UpdateRefundStatusArgs(refund_id=refund_id, status=status).model_dump()  # type: ignore[arg-type]
    return _send_write(
        "PATCH",
        f"/refunds/{validated['refund_id']}",
        {"status": validated["status"]},
        tool_name="update_refund_status",
        idempotency_key=idempotency_key,
        client=client,
    )


def execute_write_tool(
    tool_name: str,
    arguments: dict[str, Any],
    *,
    idempotency_key: str | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    validated = validate_tool_arguments(tool_name, arguments)
    if tool_name == "create_refund":
        return create_refund(**validated, idempotency_key=idempotency_key, client=client)
    if tool_name == "create_support_ticket":
        return create_support_ticket(**validated, idempotency_key=idempotency_key, client=client)
    if tool_name == "update_ticket_status":
        return update_ticket_status(**validated, idempotency_key=idempotency_key, client=client)
    if tool_name == "update_refund_status":
        return update_refund_status(**validated, idempotency_key=idempotency_key, client=client)
    raise ValueError(f"Unsupported write tool '{tool_name}'.")
