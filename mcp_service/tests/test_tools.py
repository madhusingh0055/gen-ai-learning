"""Unit tests for CloudDesk MCP tools, validation, ownership checks, and allowlists."""

from __future__ import annotations

import httpx
import pytest

from mcp_service import config
from mcp_service.clients.langgraph_client import filter_tools_for_agent
from mcp_service.server import AGENT_MCP_ALLOWLISTS, mcp
from mcp_service.tools.customer import get_customer_details, get_customer_tickets
from mcp_service.tools.hello import say_hello
from mcp_service.tools.payments import get_payment_details, get_payment_history
from mcp_service.tools.refunds import get_customer_refunds, get_refund_details
from mcp_service.tools.tickets import get_ticket_details


def _mock_client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_say_hello_valid_and_invalid() -> None:
    assert say_hello("CloudDesk") == "Hello CloudDesk, I am CloudDesk MCP!"
    with pytest.raises(ValueError):
        say_hello("   ")


@pytest.mark.parametrize("bad_id", ["", " ", "../secret", "cust 01", "a" * 65, "cust/1"])
def test_validate_identifier_rejects_unsafe_ids(bad_id: str) -> None:
    with pytest.raises(ValueError):
        config.validate_identifier(bad_id, "customer_id")


def test_customer_details_and_tickets() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/customers/cust_001":
            return httpx.Response(200, json={"id": "cust_001", "name": "Alice"})
        if request.url.path == "/customers/cust_001/tickets":
            return httpx.Response(200, json=[{"id": "tkt_1", "customer_id": "cust_001"}])
        return httpx.Response(404, json={"detail": "Not found"})

    with _mock_client(handler) as client:
        assert get_customer_details("cust_001", client=client)["customer"]["id"] == "cust_001"
        tkt_res = get_customer_tickets("cust_001", client=client)
        assert tkt_res["count"] == 1
        assert tkt_res["tickets"][0]["id"] == "tkt_1"


def test_payment_refund_ticket_ownership_guards() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/payments/pay_1":
            return httpx.Response(200, json={"id": "pay_1", "customer_id": "cust_002", "amount": 49})
        if request.url.path == "/refunds/ref_1":
            return httpx.Response(200, json={"id": "ref_1", "customer_id": "cust_002", "amount": 49})
        if request.url.path == "/tickets/tkt_1":
            return httpx.Response(
                200,
                json={
                    "id": "tkt_1",
                    "customer_id": "cust_002",
                    "status": "open",
                    "category": "billing",
                    "priority": "high",
                    "subject": "Double charge",
                    "description": "Charged twice",
                    "created_at": "2027-01-01T00:00:00Z",
                },
            )
        if request.url.path == "/customers/cust_001/payments":
            return httpx.Response(200, json=[{"id": "pay_0", "customer_id": "cust_001"}])
        if request.url.path == "/customers/cust_001/refunds":
            return httpx.Response(200, json=[])
        return httpx.Response(404)

    with _mock_client(handler) as client:
        # Allowed list endpoints
        assert get_payment_history("cust_001", client=client)["count"] == 1
        assert get_customer_refunds("cust_001", client=client)["count"] == 0

        # Mismatched owner -> 403 without leaking record
        p_err = get_payment_details("cust_001", "pay_1", client=client)
        assert p_err["status_code"] == 403
        assert "payment" not in p_err

        r_err = get_refund_details("cust_001", "ref_1", client=client)
        assert r_err["status_code"] == 403
        assert "refund" not in r_err

        t_err = get_ticket_details("cust_001", "tkt_1", client=client)
        assert t_err["status_code"] == 403
        assert "ticket" not in t_err

        # Matching owner -> allowed and preserves ticket schema
        p_ok = get_payment_details("cust_002", "pay_1", client=client)
        assert p_ok["payment"]["id"] == "pay_1"
        r_ok = get_refund_details("cust_002", "ref_1", client=client)
        assert r_ok["refund"]["id"] == "ref_1"
        t_ok = get_ticket_details("cust_002", "tkt_1", client=client)
        assert t_ok["ticket"]["subject"] == "Double charge"
        assert t_ok["ticket"]["priority"] == "high"


def test_backend_error_handling_and_sanitization() -> None:
    def not_found(req):
        return httpx.Response(404, json={"detail": "secret stack"})

    def server_err(req):
        return httpx.Response(500, text="internal traceback")

    def bad_json(req):
        return httpx.Response(200, content=b"{invalid")

    def timeout(req):
        raise httpx.ReadTimeout("timed out")

    def down(req):
        raise httpx.ConnectError("refused")

    with _mock_client(not_found) as c:
        res = get_customer_details("cust_999", client=c)
        assert res["status_code"] == 404
        assert "stack" not in res["error"]
    with _mock_client(server_err) as c:
        res = get_customer_details("cust_001", client=c)
        assert res["status_code"] == 500
        assert "traceback" not in res["error"]
    with _mock_client(bad_json) as c:
        res = get_customer_details("cust_001", client=c)
        assert res["status_code"] == 502
    with _mock_client(timeout) as c:
        res = get_customer_details("cust_001", client=c)
        assert res["status_code"] == 504
    with _mock_client(down) as c:
        res = get_customer_details("cust_001", client=c)
        assert res["status_code"] == 503


def test_bearer_token_header_propagation(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, str] = {}
    monkeypatch.setattr(config, "MCP_BACKEND_AUTH_TOKEN", "test-secret-token-xyz")

    def handler(request: httpx.Request) -> httpx.Response:
        captured["auth"] = request.headers.get("Authorization", "")
        return httpx.Response(200, json={"id": "cust_001"})

    with _mock_client(handler) as client:
        res = get_customer_details("cust_001", client=client)
        assert res["customer"]["id"] == "cust_001"
        assert captured["auth"] == "Bearer test-secret-token-xyz"


def test_server_exposes_only_read_only_tools() -> None:
    names = {t.name for t in mcp._tool_manager.list_tools()}
    assert names == {
        "say_hello",
        "get_customer_details",
        "get_customer_tickets",
        "get_ticket_details",
        "get_payment_history",
        "get_payment_details",
        "get_customer_refunds",
        "get_refund_details",
    }
    forbidden_prefixes = ("create_", "delete_", "update_", "approve_", "refund_")
    assert not any(n.startswith(forbidden_prefixes) for n in names)


def test_agent_allowlist_filtering() -> None:
    class FakeTool:
        def __init__(self, name: str):
            self.name = name

    all_tools = [FakeTool(n) for n in sorted({t for vals in AGENT_MCP_ALLOWLISTS.values() for t in vals})]
    billing = [t.name for t in filter_tools_for_agent(all_tools, "billing_agent")]
    assert set(billing) == {"get_customer_details", "get_payment_history", "get_payment_details"}
    assert "get_refund_details" not in billing

    with pytest.raises(ValueError):
        filter_tools_for_agent(all_tools, "unknown_agent")
