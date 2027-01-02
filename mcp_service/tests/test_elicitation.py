"""Integration tests for official MCP Elicitation and Roots over STDIO."""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from mcp_service.clients.elicitation_client import run_elicitation_demo, run_roots_demo


class _PaymentBackend(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/payments/pay_004":
            status, body = 200, {"id": "pay_004", "customer_id": "cust_001", "amount": 49.0, "status": "succeeded"}
        else:
            status, body = 404, {"detail": "Not found"}
        raw = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


@pytest.fixture()
def payment_backend_url() -> str:
    server = HTTPServer(("127.0.0.1", 0), _PaymentBackend)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()


def test_elicitation_accept_decline_cancel_and_unsupported(
    payment_backend_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BUSINESS_API_URL", payment_backend_url)

    acc = asyncio.run(run_elicitation_demo("cust_001", action="accept", payment_id="pay_004"))
    assert acc["is_error"] is False
    assert acc["result"]["elicited"] is True
    assert acc["result"]["payment"]["id"] == "pay_004"

    dec = asyncio.run(run_elicitation_demo("cust_001", action="decline"))
    assert dec["result"]["elicitation"]["status"] == "declined"
    assert dec["result"]["payment"] is None

    can = asyncio.run(run_elicitation_demo("cust_001", action="cancel"))
    assert can["result"]["elicitation"]["status"] == "cancelled"

    unsup = asyncio.run(run_elicitation_demo("cust_001", declare_capability=False))
    assert unsup["result"]["elicitation"]["status"] == "unsupported"


def test_roots_allowed_read_and_traversal_blocked() -> None:
    ok = asyncio.run(run_roots_demo("duplicate_charge_guide.md"))
    assert ok["is_error"] is False
    assert ok["result"]["ok"] is True
    assert ok["result"]["declared_roots_count"] == 1
    assert "duplicate" in ok["result"]["content"].lower()

    blocked = asyncio.run(run_roots_demo("../../.env"))
    assert blocked["is_error"] is True or "escapes" in str(blocked["result"]).lower()
