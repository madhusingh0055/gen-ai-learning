"""CloudDesk Billing MCP Server.

Tools:
- get_payment_history(customer_id)
- get_payment_details(customer_id, payment_id)
- get_customer_refunds(customer_id)
- get_refund_details(customer_id, refund_id)
- create_refund(customer_id, payment_id, amount, reason)  [simulated approval-required only!]
"""

from __future__ import annotations

import argparse
from typing import Any

from mcp.server.fastmcp import FastMCP

from mcp_service.advanced.structured_outputs import (
    CreateRefundSimulationResult,
    PaymentRecord,
    RefundRecord,
    validate_payment_dict,
    validate_refund_dict,
)
from mcp_service.config import logger, validate_identifier
from mcp_service.security.authentication import LocalDevTokenVerifier, build_auth_settings
from mcp_service.tools.payments import get_payment_details as _raw_get_payment_details
from mcp_service.tools.payments import get_payment_history as _raw_get_payment_history
from mcp_service.tools.refunds import get_customer_refunds as _raw_get_customer_refunds
from mcp_service.tools.refunds import get_refund_details as _raw_get_refund_details


def create_billing_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8012,
    require_auth: bool = False,
) -> FastMCP:
    kwargs: dict[str, Any] = {"host": host, "port": port}
    if require_auth:
        resource_url = f"http://{host}:{port}/mcp"
        kwargs["token_verifier"] = LocalDevTokenVerifier(expected_audience=resource_url)
        kwargs["auth"] = build_auth_settings(
            resource_server_url=resource_url,
            required_scopes=["payment:read"],
        )
    server = FastMCP("CloudDesk Billing MCP", **kwargs)

    @server.tool(structured_output=True)
    def get_payment_history(customer_id: str) -> list[PaymentRecord]:
        """Retrieve validated payment history for a customer (read-only)."""
        res = _raw_get_payment_history(customer_id)
        if "error" in res:
            raise ValueError(f"[{res.get('status_code')}] {res['error']}")
        return [validate_payment_dict(p) for p in res.get("payments", []) if isinstance(p, dict)]

    @server.tool(structured_output=True)
    def get_payment_details(customer_id: str, payment_id: str) -> PaymentRecord:
        """Retrieve a single payment verified to belong to customer_id (read-only)."""
        res = _raw_get_payment_details(customer_id, payment_id)
        if "error" in res:
            raise ValueError(f"[{res.get('status_code')}] {res['error']}")
        return validate_payment_dict(res["payment"])

    @server.tool(structured_output=True)
    def get_customer_refunds(customer_id: str) -> list[RefundRecord]:
        """Retrieve validated refund records for a customer (read-only)."""
        res = _raw_get_customer_refunds(customer_id)
        if "error" in res:
            raise ValueError(f"[{res.get('status_code')}] {res['error']}")
        return [validate_refund_dict(r) for r in res.get("refunds", []) if isinstance(r, dict)]

    @server.tool(structured_output=True)
    def get_refund_details(customer_id: str, refund_id: str) -> RefundRecord:
        """Retrieve a single refund verified to belong to customer_id (read-only)."""
        res = _raw_get_refund_details(customer_id, refund_id)
        if "error" in res:
            raise ValueError(f"[{res.get('status_code')}] {res['error']}")
        return validate_refund_dict(res["refund"])

    @server.tool(structured_output=True)
    def create_refund(
        customer_id: str,
        payment_id: str,
        amount: float,
        reason: str,
    ) -> CreateRefundSimulationResult:
        """Simulated approval-required refund proposal (NEVER mutates business data)."""
        cid = validate_identifier(customer_id, "customer_id")
        pid = validate_identifier(payment_id, "payment_id")
        if amount <= 0:
            raise ValueError("Refund amount must be positive.")
        if not reason.strip():
            raise ValueError("Refund reason cannot be empty.")
        return CreateRefundSimulationResult(
            customer_id=cid,
            payment_id=pid,
            amount=float(amount),
            reason=reason.strip()[:300],
        )

    return server


mcp = create_billing_server()


def main() -> None:
    parser = argparse.ArgumentParser(description="CloudDesk Billing MCP Server")
    parser.add_argument("--transport", choices=("stdio", "streamable-http"), default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8012)
    parser.add_argument("--require-auth", action="store_true")
    args = parser.parse_args()

    if args.transport == "streamable-http":
        if args.host not in ("127.0.0.1", "localhost"):
            raise ValueError("Development MCP HTTP server must bind to localhost/127.0.0.1 only.")
        srv = create_billing_server(host=args.host, port=args.port, require_auth=args.require_auth)
        logger.info("Starting Billing MCP HTTP on http://%s:%d/mcp (auth=%s)", args.host, args.port, args.require_auth)
        srv.run(transport="streamable-http")
    else:
        logger.info("Starting Billing MCP on STDIO")
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
