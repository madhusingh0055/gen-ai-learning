"""Tests for official A2A streaming updates and cooperative task cancellation."""

from __future__ import annotations

import asyncio
import socket
import threading
import time

import uvicorn

from a2a_service.billing.agent import BillingAgentService
from a2a_service.billing.server import create_billing_app
from a2a_service.supervisor.a2a_client import CloudDeskA2AClient, state_name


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


def _slow_billing_service() -> BillingAgentService:
    return BillingAgentService(
        history_fn=lambda cid: {
            "customer_id": cid,
            "count": 2,
            "payments": [
                {"id": "pay_003", "customer_id": cid, "amount": 49.0, "billing_period": "2026-12", "status": "succeeded"},
                {"id": "pay_004", "customer_id": cid, "amount": 49.0, "billing_period": "2026-12", "status": "succeeded"},
            ],
        }
    )


def test_streaming_status_updates_and_artifacts() -> None:
    port = _free_port()
    url = f"http://127.0.0.1:{port}/"
    app = create_billing_app(url=url, service=_slow_billing_service(), step_delay_s=0.05)
    srv, thread = _start(app, port)
    try:
        client = CloudDeskA2AClient(extra_allowed_urls={url})
        seen_states: list[str] = []
        seen_artifacts: list[str] = []

        async def _collect():
            async for ev in client.stream_events(
                url,
                "Analyze customer cust_001 payment history.",
                data={"customer_id": "cust_001", "step_delay_s": 0.05},
            ):
                if ev.HasField("task"):
                    seen_states.append(state_name(ev.task.status.state))
                elif ev.HasField("status_update"):
                    seen_states.append(state_name(ev.status_update.status.state))
                elif ev.HasField("artifact_update"):
                    seen_artifacts.append(ev.artifact_update.artifact.name)

        asyncio.run(_collect())
        assert "working" in seen_states
        assert "completed" in seen_states
        assert "billing_investigation" in seen_artifacts
    finally:
        srv.should_exit = True
        thread.join(timeout=5)


def test_task_cancellation_of_long_running_investigation() -> None:
    port = _free_port()
    url = f"http://127.0.0.1:{port}/"
    app = create_billing_app(url=url, service=_slow_billing_service(), step_delay_s=0.5)
    srv, thread = _start(app, port)
    try:
        client = CloudDeskA2AClient(extra_allowed_urls={url})

        async def _start_and_cancel():
            tid = None
            async for ev in client.stream_events(
                url,
                "Analyze customer cust_001 payment history.",
                data={"customer_id": "cust_001", "step_delay_s": 0.5},
            ):
                if ev.HasField("task"):
                    tid = ev.task.id
                    break
            assert tid is not None
            return await client.cancel_task(url, tid)

        cancelled = asyncio.run(_start_and_cancel())
        assert cancelled["status"] == "canceled"
    finally:
        srv.should_exit = True
        thread.join(timeout=5)
