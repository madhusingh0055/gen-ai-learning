"""End-to-end integration test: Supervisor -> A2A -> Billing Agent + Refund Agent -> Demo API."""

from __future__ import annotations

import asyncio
import socket
import threading
import time
from pathlib import Path

import uvicorn
from fastapi.testclient import TestClient

from a2a_service.billing.agent import BillingAgentService
from a2a_service.billing.server import create_billing_app
from a2a_service.common.persistence import SQLiteTaskRepository
from a2a_service.refund.agent import RefundAgentService
from a2a_service.refund.server import create_refund_app
from a2a_service.supervisor.api import create_supervisor_app
from a2a_service.supervisor.orchestration import SupervisorOrchestrator


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _start(app, port: int):
    cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(cfg)
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    deadline = time.time() + 10.0
    while time.time() < deadline and not server.started:
        time.sleep(0.05)
    assert server.started
    return server, t


def test_full_supervisor_billing_refund_a2a_flow_and_demo_api(tmp_path: Path) -> None:
    b_port = _free_port()
    r_port = _free_port()
    b_url = f"http://127.0.0.1:{b_port}/"
    r_url = f"http://127.0.0.1:{r_port}/"
    repo = SQLiteTaskRepository(db_path=tmp_path / "integration_tasks.sqlite")

    billing_svc = BillingAgentService(
        history_fn=lambda cid: {
            "customer_id": cid,
            "count": 2,
            "payments": [
                {"id": "pay_003", "customer_id": cid, "amount": 49.0, "billing_period": "2026-12", "status": "succeeded"},
                {"id": "pay_004", "customer_id": cid, "amount": 49.0, "billing_period": "2026-12", "status": "succeeded"},
            ],
        }
    )
    refund_svc = RefundAgentService(
        refunds_fn=lambda cid: {"customer_id": cid, "count": 0, "refunds": []},
        policy_fn=lambda: "Duplicate charges for the same billing period qualify for refund review within 30 days.",
    )

    b_srv, b_t = _start(create_billing_app(url=b_url, service=billing_svc, task_repo=repo), b_port)
    r_srv, r_t = _start(create_refund_app(url=r_url, service=refund_svc, task_repo=repo), r_port)
    try:
        orch = SupervisorOrchestrator(
            billing_url=b_url,
            refund_url=r_url,
            task_repo=repo,
            extra_allowed_urls={b_url, r_url},
        )
        sup_app = create_supervisor_app(orchestrator=orch, task_repo=repo)
        client = TestClient(sup_app)

        assert client.get("/a2a-demo/health").json()["status"] == "ok"
        agents = client.get("/a2a-demo/agents").json()
        assert agents["count"] == 2
        assert all(a["reachable"] for a in agents["agents"])

        chat_res = client.post(
            "/a2a-demo/chat",
            json={
                "message": "I was charged twice. Investigate my payments and determine refund eligibility.",
                "customer_id": "cust_001",
            },
        )
        assert chat_res.status_code == 200
        body = chat_res.json()
        assert body["status"] == "completed"
        assert body["billing_artifact"]["duplicate_detected"] is True
        assert body["billing_artifact"]["payment_ids"] == ["pay_003", "pay_004"]
        assert body["refund_artifact"]["eligible"] is True
        assert body["refund_artifact"]["executed_financial_refund"] is False
        assert body["refund_artifact"]["requires_human_approval"] is True
        assert "pay_003" in body["response"] and "pay_004" in body["response"]

        tid = body["billing_task"]["task_id"]
        t_res = client.get(f"/a2a-demo/tasks/{tid}")
        assert t_res.status_code == 200
        assert t_res.json()["status"] == "completed"
    finally:
        b_srv.should_exit = True
        r_srv.should_exit = True
        b_t.join(timeout=5)
        r_t.join(timeout=5)
