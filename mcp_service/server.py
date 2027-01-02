"""CloudDesk FastMCP server exposing read-only tools, resources, and prompts.

Run over STDIO (default):
    python -m mcp_service.server

Run over Streamable HTTP (localhost only):
    python -m mcp_service.server --transport streamable-http --port 8002
"""

from __future__ import annotations

import argparse
from typing import Any

from mcp.server.fastmcp import FastMCP

from mcp_service.config import MCP_HTTP_HOST, MCP_HTTP_PORT, logger
from mcp_service.prompts.support_prompts import (
    explain_refund_policy_prompt,
    investigate_payment_prompt,
    troubleshoot_subscription_prompt,
)
from mcp_service.resources.policies import (
    get_refund_policy_resource,
    get_subscription_policy_resource,
)
from mcp_service.tools.customer import get_customer_details as _get_customer_details
from mcp_service.tools.customer import get_customer_tickets as _get_customer_tickets
from mcp_service.tools.hello import say_hello as _say_hello
from mcp_service.tools.payments import get_payment_details as _get_payment_details
from mcp_service.tools.payments import get_payment_history as _get_payment_history
from mcp_service.tools.refunds import get_customer_refunds as _get_customer_refunds
from mcp_service.tools.refunds import get_refund_details as _get_refund_details
from mcp_service.tools.tickets import get_ticket_details as _get_ticket_details

# Multi-agent allowlists mapped to MCP tool names (enforced at application layer!)
AGENT_MCP_ALLOWLISTS: dict[str, list[str]] = {
    "billing_agent": ["get_customer_details", "get_payment_history", "get_payment_details"],
    "refund_agent": ["get_customer_details", "get_payment_history", "get_payment_details", "get_customer_refunds", "get_refund_details"],
    "account_agent": ["get_customer_details", "get_customer_tickets", "get_ticket_details"],
    "knowledge_agent": ["say_hello"],
}

mcp = FastMCP(
    "CloudDesk MCP",
    host=MCP_HTTP_HOST,
    port=MCP_HTTP_PORT,
)


@mcp.tool()
def say_hello(name: str) -> str:
    """Return a greeting from CloudDesk MCP."""
    return _say_hello(name)


@mcp.tool()
def get_customer_details(customer_id: str) -> dict[str, Any]:
    """Retrieve customer profile details by customer ID (read-only)."""
    return _get_customer_details(customer_id)


@mcp.tool()
def get_customer_tickets(customer_id: str) -> dict[str, Any]:
    """Retrieve all support tickets for a customer (read-only)."""
    return _get_customer_tickets(customer_id)


@mcp.tool()
def get_ticket_details(customer_id: str, ticket_id: str) -> dict[str, Any]:
    """Retrieve a single support ticket verified to belong to customer_id (read-only)."""
    return _get_ticket_details(customer_id, ticket_id)


@mcp.tool()
def get_payment_history(customer_id: str) -> dict[str, Any]:
    """Retrieve payment history for a customer (read-only)."""
    return _get_payment_history(customer_id)


@mcp.tool()
def get_payment_details(customer_id: str, payment_id: str) -> dict[str, Any]:
    """Retrieve a single payment verified to belong to customer_id (read-only)."""
    return _get_payment_details(customer_id, payment_id)


@mcp.tool()
def get_customer_refunds(customer_id: str) -> dict[str, Any]:
    """Retrieve refund requests for a customer (read-only)."""
    return _get_customer_refunds(customer_id)


@mcp.tool()
def get_refund_details(customer_id: str, refund_id: str) -> dict[str, Any]:
    """Retrieve a single refund verified to belong to customer_id (read-only)."""
    return _get_refund_details(customer_id, refund_id)


@mcp.resource("policy://refunds")
def refund_policy() -> str:
    """CloudDesk synthetic refund policy reference document."""
    return get_refund_policy_resource()


@mcp.resource("policy://subscriptions")
def subscription_policy() -> str:
    """CloudDesk synthetic subscription policy reference document."""
    return get_subscription_policy_resource()


@mcp.prompt()
def investigate_payment(customer_id: str) -> str:
    """Template guiding a read-only payment discrepancy investigation."""
    return investigate_payment_prompt(customer_id)


@mcp.prompt()
def explain_refund_policy() -> str:
    """Template instructing the assistant to read and summarize policy://refunds."""
    return explain_refund_policy_prompt()


@mcp.prompt()
def troubleshoot_subscription(customer_id: str) -> str:
    """Template guiding subscription status & policy troubleshooting."""
    return troubleshoot_subscription_prompt(customer_id)


def main() -> None:
    parser = argparse.ArgumentParser(description="CloudDesk FastMCP Server")
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default="stdio",
        help="Transport protocol (default: stdio).",
    )
    parser.add_argument("--host", default=MCP_HTTP_HOST)
    parser.add_argument("--port", type=int, default=MCP_HTTP_PORT)
    args = parser.parse_args()

    if args.transport == "streamable-http":
        if args.host not in ("127.0.0.1", "localhost"):
            raise ValueError("Development MCP HTTP server must bind to localhost/127.0.0.1 only.")
        mcp.settings.host = args.host
        mcp.settings.port = args.port
        logger.info("Starting CloudDesk MCP on Streamable HTTP http://%s:%d/mcp", args.host, args.port)
        mcp.run(transport="streamable-http")
    else:
        logger.info("Starting CloudDesk MCP on STDIO transport")
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
