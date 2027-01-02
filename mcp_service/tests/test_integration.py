"""Integration tests for CloudDesk MCP (STDIO, Streamable HTTP, LangGraph, FastAPI).

Note: Live NVIDIA NIM calls are NOT executed here; LangGraph integration uses a
deterministic fake chat model that returns an AIMessage with tool_calls.
"""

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

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, ToolMessage

from mcp_service.clients.http_client import call_http_tool, list_http_capabilities
from mcp_service.clients.langgraph_client import load_mcp_tools, run_mcp_chat
from mcp_service.clients.stdio_client import (
    call_stdio_tool,
    get_stdio_prompt,
    list_stdio_capabilities,
    read_stdio_resource,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _FakeBackendHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:  # noqa: N802
        routes = {
            "/customers/cust_001": (200, {"id": "cust_001", "name": "Demo Alice"}),
            "/payments/pay_100": (200, {"id": "pay_100", "customer_id": "cust_001", "amount": 49}),
            "/payments/pay_200": (200, {"id": "pay_200", "customer_id": "cust_002", "amount": 99}),
        }
        status, body = routes.get(self.path, (404, {"detail": "Not found"}))
        payload = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@pytest.fixture()
def mock_backend_url() -> str:
    server = HTTPServer(("127.0.0.1", 0), _FakeBackendHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()


def test_stdio_lifecycle_and_mock_backend(mock_backend_url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BUSINESS_API_URL", mock_backend_url)

    caps = asyncio.run(list_stdio_capabilities())
    assert caps["server_name"] == "CloudDesk MCP"
    assert len(caps["tools"]) == 8
    assert len(caps["resources"]) == 2
    assert len(caps["prompts"]) == 3

    hello = asyncio.run(call_stdio_tool("say_hello", {"name": "CloudDesk"}))
    assert hello["result"]["is_error"] is False
    assert hello["result"]["content"] == "Hello CloudDesk, I am CloudDesk MCP!"

    # Verified backend read over STDIO
    p_ok = asyncio.run(
        call_stdio_tool("get_payment_details", {"customer_id": "cust_001", "payment_id": "pay_100"})
    )
    assert p_ok["result"]["content"]["payment"]["id"] == "pay_100"

    # Cross-customer authorization denied over STDIO
    p_denied = asyncio.run(
        call_stdio_tool("get_payment_details", {"customer_id": "cust_001", "payment_id": "pay_200"})
    )
    assert p_denied["result"]["content"]["status_code"] == 403
    assert "payment" not in p_denied["result"]["content"]

    res = asyncio.run(read_stdio_resource("policy://refunds"))
    assert any("refund" in c.lower() for c in res["contents"])

    prm = asyncio.run(get_stdio_prompt("investigate_payment", {"customer_id": "cust_001"}))
    assert "cust_001" in prm["messages"][0]["content"]


def test_streamable_http_localhost_lifecycle() -> None:
    port = _free_port()
    url = f"http://127.0.0.1:{port}/mcp"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "mcp_service.server",
            "--transport",
            "streamable-http",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        # Wait for TCP port to open
        deadline = time.time() + 15.0
        ready = False
        while time.time() < deadline:
            if proc.poll() is not None:
                err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                raise RuntimeError(f"MCP HTTP server exited early: {err}")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    ready = True
                    break
            except OSError:
                time.sleep(0.2)
        assert ready, "Streamable HTTP MCP server did not start in time."

        caps = asyncio.run(list_http_capabilities(url=url))
        assert caps["transport"] == "streamable-http"
        assert len(caps["tools"]) == 8

        hello = asyncio.run(call_http_tool("say_hello", {"name": "HTTP"}, url=url))
        assert hello["result"]["content"] == "Hello HTTP, I am CloudDesk MCP!"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_langchain_adapter_and_langgraph_tool_node() -> None:
    tools = asyncio.run(load_mcp_tools("stdio", agent_id="billing_agent"))
    assert {t.name for t in tools} == {
        "get_customer_details",
        "get_payment_history",
        "get_payment_details",
    }

    class _FakeToolCallingModel:
        def bind_tools(self, bound_tools):
            self._bound_names = [t.name for t in bound_tools]
            return self

        def invoke(self, messages):
            if not any(isinstance(m, ToolMessage) for m in messages):
                return AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "call_1", "name": "say_hello", "args": {"name": "LangGraph"}}
                    ],
                )
            tool_msg = next(m for m in reversed(messages) if isinstance(m, ToolMessage))
            return AIMessage(content=f"Verified tool output: {tool_msg.content}")

    out = asyncio.run(
        run_mcp_chat(
            "Say hello to LangGraph",
            transport="stdio",
            agent_id="knowledge_agent",
            model=_FakeToolCallingModel(),
        )
    )
    assert out["tools_used"] == ["say_hello"]
    assert "Hello LangGraph, I am CloudDesk MCP!" in out["response"]
    assert out["available_tools"] == ["say_hello"]


def test_fastapi_mcp_demo_endpoints_and_no_jiter() -> None:
    ai_dir = str(REPO_ROOT / "ai_service")
    if ai_dir not in sys.path:
        sys.path.insert(0, ai_dir)

    import main as ai_main  # noqa: PLC0415

    client = TestClient(ai_main.app)

    openapi = ai_main.app.openapi()
    op_count = sum(len(methods) for methods in openapi["paths"].values())
    assert op_count == 166, f"Expected 166 OpenAPI operations, got {op_count}"

    r_hello = client.post("/mcp-demo/hello", json={"name": "Swagger", "transport": "stdio"})
    assert r_hello.status_code == 200
    assert r_hello.json()["result"]["content"] == "Hello Swagger, I am CloudDesk MCP!"

    r_tools = client.get("/mcp-demo/tools", params={"transport": "stdio", "agent_id": "billing_agent"})
    assert r_tools.status_code == 200
    assert r_tools.json()["count"] == 3

    r_res = client.get("/mcp-demo/resources", params={"transport": "stdio"})
    assert r_res.status_code == 200
    assert r_res.json()["count"] == 2

    r_prm = client.get("/mcp-demo/prompts", params={"transport": "stdio"})
    assert r_prm.status_code == 200
    assert r_prm.json()["count"] == 3

    r_forbidden = client.post(
        "/mcp-demo/invoke",
        json={
            "tool_name": "get_payment_details",
            "arguments": {"customer_id": "cust_001", "payment_id": "pay_001"},
            "transport": "stdio",
            "agent_id": "knowledge_agent",
        },
    )
    assert r_forbidden.status_code == 403

    r_health = client.get("/mcp-demo/health")
    assert r_health.status_code == 200
    assert r_health.json()["stdio"]["reachable"] is True

    assert "jiter" not in sys.modules
