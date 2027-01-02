"""CloudDesk Customer MCP Server.

Tools:
- get_customer_details(customer_id)
- get_customer_tickets(customer_id)
- investigate_customer_account(customer_id)  [progress reporting + cancellation]
- investigate_payment_with_elicitation(customer_id)  [official ctx.elicit()]
"""

from __future__ import annotations

import argparse
from typing import Any

from mcp.server.fastmcp import Context, FastMCP

from mcp_service.advanced.elicitation import request_payment_id_via_elicitation
from mcp_service.advanced.progress import run_customer_investigation
from mcp_service.advanced.structured_outputs import (
    CustomerRecord,
    InvestigationSummary,
    TicketRecord,
    validate_customer_dict,
    validate_ticket_dict,
)
from mcp_service.config import backend_get, logger, validate_identifier
from mcp_service.security.authentication import LocalDevTokenVerifier, build_auth_settings
from mcp_service.tools.customer import get_customer_details as _raw_get_customer
from mcp_service.tools.customer import get_customer_tickets as _raw_get_tickets


def create_customer_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8011,
    require_auth: bool = False,
) -> FastMCP:
    kwargs: dict[str, Any] = {"host": host, "port": port}
    if require_auth:
        resource_url = f"http://{host}:{port}/mcp"
        kwargs["token_verifier"] = LocalDevTokenVerifier(expected_audience=resource_url)
        kwargs["auth"] = build_auth_settings(
            resource_server_url=resource_url,
            required_scopes=["customer:read"],
        )
    server = FastMCP("CloudDesk Customer MCP", **kwargs)

    @server.tool(structured_output=True)
    def get_customer_details(customer_id: str) -> CustomerRecord:
        """Retrieve validated customer profile details (read-only)."""
        res = _raw_get_customer(customer_id)
        if "error" in res:
            raise ValueError(f"[{res.get('status_code')}] {res['error']}")
        return validate_customer_dict(res["customer"])

    @server.tool(structured_output=True)
    def get_customer_tickets(customer_id: str) -> list[TicketRecord]:
        """Retrieve validated support tickets for a customer (read-only)."""
        res = _raw_get_tickets(customer_id)
        if "error" in res:
            raise ValueError(f"[{res.get('status_code')}] {res['error']}")
        return [validate_ticket_dict(t) for t in res.get("tickets", []) if isinstance(t, dict)]

    @server.tool(structured_output=True)
    async def investigate_customer_account(
        customer_id: str,
        ctx: Context,
        correlation_id: str | None = None,
        stage_delay_s: float = 0.0,
    ) -> InvestigationSummary:
        """Run a 5-stage read-only investigation emitting MCP progress notifications."""
        delay = min(max(stage_delay_s, 0.0), 1.0)
        return await run_customer_investigation(
            customer_id,
            ctx=ctx,
            correlation_id=correlation_id,
            stage_delay_s=delay,
        )

    @server.tool()
    async def investigate_payment_with_elicitation(
        customer_id: str,
        ctx: Context,
        payment_id: str | None = None,
    ) -> dict[str, Any]:
        """Demonstrate server-initiated MCP elicitation when payment_id is missing."""
        cid = validate_identifier(customer_id, "customer_id")
        pid = validate_identifier(payment_id, "payment_id") if payment_id else None

        if not pid:
            elicit_res = await request_payment_id_via_elicitation(
                ctx,
                f"No payment ID was supplied for customer {cid}. Please provide the payment ID (e.g. pay_004).",
            )
            if elicit_res["status"] != "accepted":
                return {"customer_id": cid, "elicitation": elicit_res, "payment": None}
            pid = elicit_res["payment_id"]

        res = backend_get(f"/payments/{pid}")
        if not res["ok"]:
            return {"customer_id": cid, "payment_id": pid, "error": res["error"], "status_code": res["status_code"]}
        payment = res["data"]
        if not isinstance(payment, dict) or payment.get("customer_id") != cid:
            return {
                "customer_id": cid,
                "payment_id": pid,
                "status_code": 403,
                "error": "Payment does not belong to the specified customer.",
            }
        return {"customer_id": cid, "payment_id": pid, "payment": payment, "elicited": payment_id is None}

    return server


mcp = create_customer_server()


def main() -> None:
    parser = argparse.ArgumentParser(description="CloudDesk Customer MCP Server")
    parser.add_argument("--transport", choices=("stdio", "streamable-http"), default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8011)
    parser.add_argument("--require-auth", action="store_true")
    args = parser.parse_args()

    if args.transport == "streamable-http":
        if args.host not in ("127.0.0.1", "localhost"):
            raise ValueError("Development MCP HTTP server must bind to localhost/127.0.0.1 only.")
        srv = create_customer_server(host=args.host, port=args.port, require_auth=args.require_auth)
        logger.info("Starting Customer MCP HTTP on http://%s:%d/mcp (auth=%s)", args.host, args.port, args.require_auth)
        srv.run(transport="streamable-http")
    else:
        logger.info("Starting Customer MCP on STDIO")
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
