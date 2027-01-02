"""Tests for repository interface, job queue, reliability, logging, ops API & load test."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from deployment.jobs.worker import LocalJobQueue
from deployment.logging_json import emit_json_log
from deployment.ops_api import create_ops_app
from deployment.persistence.repository import JsonBusinessRepository, PostgresBusinessRepository
from deployment.reliability import CircuitBreaker, CircuitBreakerOpenError, retry_idempotent
from deployment.scripts.load_test import run_local_load_test

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def test_json_and_postgres_repositories() -> None:
    repo = JsonBusinessRepository(REPO_ROOT / "backend" / "data")
    assert repo.get_customer("cust_001") is not None
    assert len(repo.list_payments("cust_001")) >= 1

    with pytest.raises(ValueError):
        PostgresBusinessRepository("sqlite:///bad.db")
    pg = PostgresBusinessRepository("postgresql://u:p@localhost:5432/db")
    with pytest.raises(RuntimeError):
        pg.get_customer("cust_001")


def test_background_job_queue_retries_and_idempotency() -> None:
    q = LocalJobQueue()
    j1, replayed1 = q.submit("batch_eval", idempotency_key="ik-1", max_retries=2)
    j2, replayed2 = q.submit("batch_eval", idempotency_key="ik-1", max_retries=2)
    assert replayed1 is False and replayed2 is True and j1.job_id == j2.job_id

    state = {"n": 0}
    async def flaky():
        state["n"] += 1
        if state["n"] < 2:
            raise RuntimeError("transient")
        return {"ok": True}

    done = asyncio.run(q.execute(j1.job_id, flaky))
    assert done.status == "completed" and done.attempts == 2


def test_retry_idempotent_only_and_circuit_breaker() -> None:
    calls = {"n": 0}
    async def fail():
        calls["n"] += 1
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        asyncio.run(retry_idempotent(fail, is_idempotent=False, max_retries=3))
    assert calls["n"] == 1  # Non-idempotent writes must NEVER blindly retry!

    cb = CircuitBreaker(failure_threshold=2, reset_seconds=60)
    cb.record_failure()
    cb.record_failure()
    with pytest.raises(CircuitBreakerOpenError):
        asyncio.run(retry_idempotent(fail, is_idempotent=True, breaker=cb))


def test_ops_endpoints_json_logging_and_load_test() -> None:
    rec = emit_json_log(service="api", environment="testing", extra={"api_key": "secret123"})
    assert rec["extra"]["api_key"] == "[REDACTED]"

    client = TestClient(create_ops_app())
    assert client.get("/health/live").json()["status"] == "alive"
    assert client.get("/health/ready").json()["status"] == "ready"
    assert client.get("/health/startup").json()["status"] == "started"
    assert "clouddesk_requests_total" in client.get("/metrics").text
    ver = client.get("/version").json()
    assert "version" in ver and "api_key" not in str(ver).lower()

    load = run_local_load_test(total_requests=40, concurrency=4)
    assert load["error_rate"] == 0.0 and load["rps"] > 0
