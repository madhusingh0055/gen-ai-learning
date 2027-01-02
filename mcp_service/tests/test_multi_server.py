"""Tests for the 3 split MCP servers, MultiServerMCPClient, structured outputs, and HTTP auth."""

from __future__ import annotations

import asyncio
import json
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import httpx
import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from mcp_service.advanced.structured_outputs import validate_payment_dict
from mcp_service.clients.multi_server_client import (
    detect_tool_collisions,
    discover_multi_server_tools,
)
from mcp_service.security.token_validation import make_dev_token
from mcp_service.servers.billing_server import mcp as billing_mcp
from mcp_service.servers.customer_server import mcp as customer_mcp
from mcp_service.servers.knowledge_server import mcp as knowledge_mcp

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _FakeBackend(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:  # noqa: N802
        routes = {
            "/customers/cust_001": (200, {"id": "cust_001", "name": "Alice", "email": "a@example.com", "subscription_plan": "pro", "status": "active"}),
            "/customers/cust_001/payments": (200, [
                {"id": "pay_003", "customer_id": "cust_001", "amount": 49.0, "currency": "USD", "billing_period": "2026-12", "status": "succeeded", "created_at": "2026-12-01T09:00:00Z"},
                {"id": "pay_004", "customer_id": "cust_001", "amount": 49.0, "currency": "USD", "billing_period": "2026-12", "status": "succeeded", "created_at": "2026-12-01T09:02:14Z"},
            ]),
            "/customers/cust_001/refunds": (200, []),
            "/customers/cust_001/tickets": (200, []),
        }
        status, body = routes.get(self.path, (404, {"detail": "Not found"}))
        raw = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def test_split_server_registrations() -> None:
    c_tools = {t.name for t in customer_mcp._tool_manager.list_tools()}
    b_tools = {t.name for t in billing_mcp._tool_manager.list_tools()}
    k_tools = {t.name for t in knowledge_mcp._tool_manager.list_tools()}
    k_res = {str(r.uri) for r in knowledge_mcp._resource_manager.list_resources()}

    assert {"get_customer_details", "get_customer_tickets", "investigate_customer_account", "investigate_payment_with_elicitation"} == c_tools
    assert {"get_payment_history", "get_payment_details", "get_customer_refunds", "get_refund_details", "create_refund"} == b_tools
    assert {"search_knowledge", "retrieve_policy", "search_troubleshooting_docs", "read_support_doc", "summarize_article_via_sampling", "trigger_resource_list_changed_demo"} == k_tools
    assert k_res == {"policy://refunds", "policy://subscriptions"}


def test_collision_detection_and_structured_payment_model() -> None:
    collisions = detect_tool_collisions({"a": ["ping", "x"], "b": ["ping", "y"]})
    assert collisions == {"ping": ["a", "b"]}

    rec = validate_payment_dict(
        {"id": "PAY-102", "customer_id": "C001", "amount": 1499, "currency": "INR", "status": "completed"}
    )
    assert rec.payment_id == "PAY-102"
    assert rec.amount == 1499.0
    assert rec.currency == "INR"


def _ormsgpack_blocked_reason() -> str | None:
    try:
        import langgraph.types  # noqa: F401
        return None
    except ImportError as exc:
        return f"Environment DLL policy blocked langgraph/ormsgpack: {exc}"


_ORMSGPACK_BLOCK = _ormsgpack_blocked_reason()


@pytest.mark.skipif(_ORMSGPACK_BLOCK is not None, reason=_ORMSGPACK_BLOCK or "")
def test_multi_server_client_discovers_all_three_and_handles_bad_server() -> None:
    res = asyncio.run(discover_multi_server_tools(tool_name_prefix=True))
    assert res["errors"] == {}
    assert set(res["tools_by_server"].keys()) == {"customer", "billing", "knowledge"}
    assert res["collisions"] == {}
    prefixed_names = {t.name for t in res["tools"]}
    assert "customer_get_customer_details" in prefixed_names
    assert "billing_get_payment_history" in prefixed_names
    assert "knowledge_retrieve_policy" in prefixed_names

    # Connection failure isolation
    bad_res = asyncio.run(
        discover_multi_server_tools(
            connections={"broken": {"transport": "streamable_http", "url": "http://127.0.0.1:1/mcp"}},
            timeout_seconds=1.5,
        )
    )
    assert "broken" in bad_res["errors"]


def test_authenticated_streamable_http_billing_server() -> None:
    port = _free_port()
    url = f"http://127.0.0.1:{port}/mcp"
    secret = "unit-test-only-ephemeral-secret-32bytes-min!!"
    import os

    env = os.environ.copy()
    env["MCP_DEV_JWT_SECRET"] = secret

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "mcp_service.servers.billing_server",
            "--transport",
            "streamable-http",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--require-auth",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        deadline = time.time() + 15.0
        ready = False
        while time.time() < deadline:
            if proc.poll() is not None:
                err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                raise RuntimeError(f"Auth billing server exited early: {err}")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    ready = True
                    break
            except OSError:
                time.sleep(0.2)
        assert ready

        # 1. Missing bearer token must be rejected with 401
        r_missing = httpx.post(url, json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, timeout=5.0)
        assert r_missing.status_code == 401

        # 2. Wrong audience token must be rejected with 401
        bad_tok = make_dev_token(audience="http://127.0.0.1:9999/mcp", scopes=["payment:read"], secret=secret)
        r_bad = httpx.post(
            url,
            headers={"Authorization": f"Bearer {bad_tok}"},
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            timeout=5.0,
        )
        assert r_bad.status_code == 401

        # 3. Valid scoped token succeeds and exposes structuredContent on create_refund simulation
        good_tok = make_dev_token(audience=url, scopes=["payment:read"], secret=secret)

        async def _call_with_auth():
            async with httpx.AsyncClient(headers={"Authorization": f"Bearer {good_tok}"}, timeout=10.0) as hc:
                async with streamable_http_client(url, http_client=hc) as (read, write, _):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        tools = await session.list_tools()
                        sim = await session.call_tool(
                            "create_refund",
                            {"customer_id": "cust_001", "payment_id": "pay_004", "amount": 49.0, "reason": "duplicate"},
                        )
                        return tools, sim

        tools, sim = asyncio.run(_call_with_auth())
        assert len(tools.tools) == 5
        assert sim.structuredContent is not None
        assert sim.structuredContent["status"] == "approval_required"
        assert sim.structuredContent["executed"] is False
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
