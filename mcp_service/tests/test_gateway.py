"""Tests for Progress, Cancellation, Notifications, Gateway, Observability, LangGraph & FastAPI."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from mcp_service.advanced.cancellation import CancellationToken
from mcp_service.advanced.progress import run_customer_investigation
from mcp_service.clients.stdio_client import _build_safe_env
from mcp_service.gateway.app import MCPGateway
from mcp_service.observability.audit import AuditLogger
from mcp_service.observability.metrics import MetricsRegistry
from mcp_service.observability.tracing import TraceStore
from mcp_service.security.authentication import AuthenticatedPrincipal
from mcp_service.security.token_validation import make_dev_token


def _ormsgpack_blocked_reason() -> str | None:
    try:
        import langgraph.graph  # noqa: F401
        return None
    except ImportError as exc:
        return f"Environment DLL policy blocked langgraph/ormsgpack: {exc}"


_ORMSGPACK_BLOCK = _ormsgpack_blocked_reason()

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _fake_fetcher(path: str) -> dict:
    data = {
        "/customers/cust_001": {"id": "cust_001", "name": "Alice", "subscription_plan": "pro", "status": "active"},
        "/customers/cust_001/payments": [
            {"id": "pay_003", "customer_id": "cust_001", "amount": 49.0, "currency": "USD", "billing_period": "2026-12", "status": "succeeded"},
            {"id": "pay_004", "customer_id": "cust_001", "amount": 49.0, "currency": "USD", "billing_period": "2026-12", "status": "succeeded"},
        ],
        "/customers/cust_001/refunds": [],
        "/customers/cust_001/tickets": [],
    }
    if path in data:
        return {"ok": True, "status_code": 200, "data": data[path]}
    return {"ok": False, "status_code": 404, "error": "Not found"}


def test_progress_reporting_and_cancellation() -> None:
    events: list[tuple[float, float | None, str | None]] = []

    class _FakeCtx:
        async def report_progress(self, progress: float, total: float | None = None, message: str | None = None) -> None:
            events.append((progress, total, message))

    full = asyncio.run(
        run_customer_investigation("cust_001", ctx=_FakeCtx(), correlation_id="corr-1", fetcher=_fake_fetcher)
    )
    assert full.status == "completed"
    assert len(full.stages_completed) == 5
    assert len(full.duplicate_payment_groups) == 1
    assert [e[0] for e in events] == [1, 2, 3, 4, 5]

    token = CancellationToken()

    def _cancelling_fetcher(path: str) -> dict:
        res = _fake_fetcher(path)
        if path.endswith("/payments"):
            token.cancel("user_aborted")
        return res

    partial = asyncio.run(
        run_customer_investigation(
            "cust_001",
            correlation_id="corr-2",
            fetcher=_cancelling_fetcher,
            cancel_token=token,
        )
    )
    assert partial.status == "partial"
    assert partial.stages_completed == ["retrieve_customer", "retrieve_payments"]
    assert partial.customer is not None
    assert len(partial.payments) == 2
    assert partial.refunds == []


def test_official_notification_over_stdio() -> None:
    seen: list[str] = []

    async def _msg_handler(message) -> None:
        method = getattr(getattr(message, "root", None), "method", None)
        if method:
            seen.append(str(method))

    async def _run():
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "mcp_service.servers.knowledge_server", "--transport", "stdio"],
            cwd=str(REPO_ROOT),
            env=_build_safe_env() or None,
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write, message_handler=_msg_handler) as session:
                await session.initialize()
                await session.call_tool("trigger_resource_list_changed_demo", {})
                await asyncio.sleep(0.1)

    asyncio.run(_run())
    assert "notifications/resources/list_changed" in seen


@pytest.mark.skipif(_ORMSGPACK_BLOCK is not None, reason=_ORMSGPACK_BLOCK or "")
def test_gateway_langgraph_supervisor_and_observability() -> None:
    from mcp_service.langgraph_mcp_workflow import run_supervisor_mcp_workflow
    async def mock_executor(server_id: str, tool_name: str, args: dict):
        if server_id == "billing" and tool_name == "get_payment_history":
            return {"content": _fake_fetcher("/customers/cust_001/payments")["data"]}
        if server_id == "billing" and tool_name == "get_customer_refunds":
            return {"content": []}
        if server_id == "customer" and tool_name == "get_customer_details":
            return {"content": _fake_fetcher("/customers/cust_001")["data"]}
        if server_id == "knowledge" and tool_name == "retrieve_policy":
            return {"content": {"uri": "policy://refunds", "content": "Duplicate charges qualify for refund review."}}
        return {"content": {}}

    traces = TraceStore()
    metrics = MetricsRegistry()
    audit = AuditLogger()
    gw = MCPGateway(executor=mock_executor, trace_store=traces, metrics=metrics, audit_logger=audit)

    principal = AuthenticatedPrincipal(
        subject="alice",
        customer_id="cust_001",
        scopes=["customer:read", "payment:read", "refund:read", "knowledge:read"],
    )
    out = asyncio.run(
        run_supervisor_mcp_workflow(
            "I was charged twice last month. Investigate the payment and explain refund eligibility.",
            customer_id="cust_001",
            gateway=gw,
            principal=principal,
            request_id="req-sup-1",
        )
    )
    assert out["execution_trace"] == [
        "billing_agent",
        "account_agent",
        "knowledge_agent",
        "verification_agent",
        "supervisor",
    ]
    assert out["verification"]["duplicate_found"] is True
    assert out["verification"]["grounded"] is True
    assert "pay_003" in out["response"] and "pay_004" in out["response"]
    assert len(traces.get("req-sup-1")) == 4
    assert len(audit.list_records(request_id="req-sup-1")) == 4
    assert metrics.snapshot()["counts"]

    # Confirm secret redaction in audit log
    rec = audit.log(
        request_id="r-sec", correlation_id="c-sec", actor="alice",
        server="billing", tool="get_payment_history", decision="allowed",
        metadata={"authorization": "Bearer super-secret"},
    )
    assert rec.metadata["authorization"] == "[REDACTED]"


def test_gateway_orchestration_and_audit_redaction() -> None:
    async def mock_executor(server_id: str, tool_name: str, args: dict):
        if server_id == "billing" and tool_name == "get_payment_history":
            return {"content": _fake_fetcher("/customers/cust_001/payments")["data"]}
        return {"content": {}}

    traces = TraceStore()
    metrics = MetricsRegistry()
    audit = AuditLogger()
    gw = MCPGateway(executor=mock_executor, trace_store=traces, metrics=metrics, audit_logger=audit)

    tok = make_dev_token(customer_id="cust_001", scopes=["payment:read"])
    res = asyncio.run(
        gw.invoke_tool(
            "get_payment_history",
            {"customer_id": "cust_001"},
            server_id="billing",
            authorization_header=f"Bearer {tok}",
            request_id="req-gw-1",
        )
    )
    assert res["ok"] is True
    assert len(traces.get("req-gw-1")) == 1
    assert len(audit.list_records(request_id="req-gw-1")) == 1
    assert metrics.snapshot()["counts"]

    rec = audit.log(
        request_id="r-sec", correlation_id="c-sec", actor="alice",
        server="billing", tool="get_payment_history", decision="allowed",
        metadata={"authorization": "Bearer super-secret"},
    )
    assert rec.metadata["authorization"] == "[REDACTED]"


@pytest.mark.skipif(_ORMSGPACK_BLOCK is not None, reason=_ORMSGPACK_BLOCK or "")
def test_fastapi_mcp_advanced_endpoints_auth_and_no_jiter() -> None:
    ai_dir = str(REPO_ROOT / "ai_service")
    if ai_dir not in sys.path:
        sys.path.insert(0, ai_dir)

    import main as ai_main  # noqa: PLC0415

    client = TestClient(ai_main.app)
    openapi = ai_main.app.openapi()
    op_count = sum(len(methods) for methods in openapi["paths"].values())
    assert op_count == 173, f"Expected 173 OpenAPI operations, got {op_count}"

    assert client.get("/mcp-advanced/health").status_code == 200
    assert client.get("/mcp-advanced/servers").json()["count"] == 3
    assert client.get("/mcp-advanced/tools").json()["count"] >= 14

    # Sensitive endpoints require bearer authentication
    assert client.post("/mcp-advanced/invoke", json={"tool_name": "search_knowledge", "arguments": {"query": "refund"}}).status_code == 401
    assert client.post("/mcp-advanced/chat", json={"message": "charged twice"}).status_code == 401
    assert client.post("/mcp-advanced/investigate", json={"customer_id": "cust_001"}).status_code == 401
    assert client.get("/mcp-advanced/traces/req-1").status_code == 401

    tok = make_dev_token(customer_id="cust_001", scopes=["customer:read", "payment:read", "refund:read", "knowledge:read"])
    headers = {"Authorization": f"Bearer {tok}"}

    # Cross-customer investigation rejected with 403
    assert client.post("/mcp-advanced/investigate", headers=headers, json={"customer_id": "cust_002"}).status_code == 403

    # Valid authenticated knowledge gateway call
    r_inv = client.post(
        "/mcp-advanced/invoke",
        headers=headers,
        json={"server_id": "knowledge", "tool_name": "retrieve_policy", "arguments": {"topic": "refunds"}},
    )
    assert r_inv.status_code == 200
    req_id = r_inv.json()["request_id"]

    r_tr = client.get(f"/mcp-advanced/traces/{req_id}", headers=headers)
    assert r_tr.status_code == 200
    assert len(r_tr.json()["spans"]) == 1

    assert "jiter" not in sys.modules
