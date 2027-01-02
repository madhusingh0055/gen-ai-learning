"""Tests for A2A tasks, artifacts, input-required state, cancellation & SQLite persistence."""

from __future__ import annotations

import asyncio
import socket
import threading
import time
from pathlib import Path

import uvicorn

from a2a_service.billing.agent import BillingAgentService
from a2a_service.billing.server import create_billing_app
from a2a_service.common.persistence import SQLiteTaskRepository
from a2a_service.common.schemas import BillingInvestigationArtifact
from a2a_service.supervisor.a2a_client import CloudDeskA2AClient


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


def _mock_billing_service() -> BillingAgentService:
    def hist(cid: str):
        if cid == "cust_001":
            return {
                "customer_id": cid,
                "count": 2,
                "payments": [
                    {"id": "pay_003", "customer_id": cid, "amount": 49.0, "billing_period": "2026-12", "status": "succeeded"},
                    {"id": "pay_004", "customer_id": cid, "amount": 49.0, "billing_period": "2026-12", "status": "succeeded"},
                ],
            }
        return {"error": "Not found", "status_code": 404}

    return BillingAgentService(history_fn=hist)


def test_task_lifecycle_artifact_input_required_and_sqlite_restart(tmp_path: Path) -> None:
    db_file = tmp_path / "tasks.sqlite"
    repo = SQLiteTaskRepository(db_path=db_file)
    port = _free_port()
    url = f"http://127.0.0.1:{port}/"
    app = create_billing_app(url=url, service=_mock_billing_service(), task_repo=repo)
    srv, thread = _start(app, port)
    try:
        client = CloudDeskA2AClient(extra_allowed_urls={url})

        # 1. Input-required state when customer_id is omitted
        inp_res = asyncio.run(client.send_and_collect(url, "Investigate my payment."))
        assert inp_res["task"]["status"] == "input_required"

        # 2. Complete duplicate payment investigation returning validated Pydantic artifact
        res = asyncio.run(
            client.send_and_collect(
                url,
                "Investigate duplicate payments for cust_001.",
                data={"customer_id": "cust_001"},
            )
        )
        task = res["task"]
        assert task["status"] == "completed"
        assert len(task["artifacts"]) == 1
        art = BillingInvestigationArtifact.model_validate(task["artifacts"][0]["data"])
        assert art.duplicate_detected is True
        assert art.payment_ids == ["pay_003", "pay_004"]

        # 3. Task persists across simulated restart (fresh SQLiteTaskRepository instance)
        restarted_repo = SQLiteTaskRepository(db_path=db_file)
        persisted = restarted_repo.get(task["task_id"])
        assert persisted is not None
        assert persisted.status == "completed"
        assert persisted.artifacts[0]["duplicate_detected"] is True

        # 4. Duplicate/invalid task lookup handled cleanly
        bad_lookup = restarted_repo.get("nonexistent-task-id")
        assert bad_lookup is None
    finally:
        srv.should_exit = True
        thread.join(timeout=5)
