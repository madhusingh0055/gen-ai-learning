"""Read-only tools that fetch customer support data from the business backend.

Key concepts for learning:
- Tool execution:
  - The LLM never executes Python code or calls HTTP APIs itself. It only
    outputs a structured request asking our application to run a named function
    with specific arguments.
  - Our Python code actually performs the HTTP request via HTTPX and sends the
    factual result back to the LLM.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

# Prefer httpx when installed; fall back to httpx2 (bundled with openai>=3.x).
try:
    import httpx
except ImportError:
    import httpx2 as httpx

from config import BUSINESS_API_URL

REQUEST_TIMEOUT_SECONDS = 10.0


def _validate_id(value: str, field_name: str) -> str:
    clean_value = str(value).strip()
    if not clean_value:
        raise ValueError(f"{field_name} cannot be empty.")
    return clean_value


def _get_json(path: str) -> Any:
    """Perform a read-only GET request against the business backend."""
    url = f"{BUSINESS_API_URL}{path}"
    try:
        response = httpx.get(url, timeout=REQUEST_TIMEOUT_SECONDS)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        try:
            detail = exc.response.json().get("detail", exc.response.text)
        except Exception:
            detail = exc.response.text
        return {
            "error": f"Business API returned HTTP {exc.response.status_code}.",
            "status_code": exc.response.status_code,
            "detail": detail,
        }
    except httpx.TimeoutException:
        return {"error": f"Business API request timed out for {path}."}
    except httpx.RequestError as exc:
        return {
            "error": (
                f"Could not connect to business backend at {BUSINESS_API_URL}: {exc}"
            )
        }
    except ValueError:
        return {"error": "Business API returned invalid JSON."}


def get_customer_details(customer_id: str) -> Any:
    """Retrieve customer account details using customer_id (GET /customers/{id})."""
    try:
        clean_id = _validate_id(customer_id, "customer_id")
    except ValueError as exc:
        return {"error": str(exc)}
    return _get_json(f"/customers/{quote(clean_id, safe='')}")


def get_payment_history(customer_id: str) -> Any:
    """Retrieve all payments for a customer (GET /customers/{id}/payments)."""
    try:
        clean_id = _validate_id(customer_id, "customer_id")
    except ValueError as exc:
        return {"error": str(exc)}
    return _get_json(f"/customers/{quote(clean_id, safe='')}/payments")


def get_payment_details(payment_id: str) -> Any:
    """Retrieve details for a single payment (GET /payments/{id})."""
    try:
        clean_id = _validate_id(payment_id, "payment_id")
    except ValueError as exc:
        return {"error": str(exc)}
    return _get_json(f"/payments/{quote(clean_id, safe='')}")


def get_customer_refunds(customer_id: str) -> Any:
    """Retrieve all refunds for a customer (GET /customers/{id}/refunds)."""
    try:
        clean_id = _validate_id(customer_id, "customer_id")
    except ValueError as exc:
        return {"error": str(exc)}
    return _get_json(f"/customers/{quote(clean_id, safe='')}/refunds")


def get_customer_tickets(customer_id: str) -> Any:
    """Retrieve all support tickets for a customer (GET /customers/{id}/tickets)."""
    try:
        clean_id = _validate_id(customer_id, "customer_id")
    except ValueError as exc:
        return {"error": str(exc)}
    return _get_json(f"/customers/{quote(clean_id, safe='')}/tickets")


def get_refund_details(refund_id: str) -> Any:
    """Retrieve details for a single refund (GET /refunds/{id})."""
    try:
        clean_id = _validate_id(refund_id, "refund_id")
    except ValueError as exc:
        return {"error": str(exc)}
    return _get_json(f"/refunds/{quote(clean_id, safe='')}")
