"""Integration tests for evaluator, ContextAssembler & /context/* FastAPI endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from context_engineering.api import create_context_app
from context_engineering.evaluator import run_strategy_evaluation
from mcp_service.security.token_validation import make_dev_token


def test_strategy_evaluator_compares_all_six_strategies() -> None:
    res = run_strategy_evaluation()
    names = [s["strategy"] for s in res["strategies"]]
    assert names == [
        "full_context",
        "sliding_window",
        "summarization",
        "semantic_memory",
        "dynamic_assembly",
        "compaction",
    ]
    assert all(not s["cross_customer_leakage"] for s in res["strategies"])
    by_name = {s["strategy"]: s for s in res["strategies"]}
    assert by_name["summarization"]["fact_retention"] == 1.0
    assert by_name["dynamic_assembly"]["fact_retention"] == 1.0


def test_context_fastapi_endpoints_and_auth() -> None:
    client = TestClient(create_context_app())

    assert client.get("/context/budget").status_code == 200
    assert client.get("/context/metrics").status_code == 200
    assert client.post("/context/count-tokens", json={"user_message": "PAY-102 duplicate"}).status_code == 200
    assert client.post("/context/compress", json={"text": "pay_004 duplicate " * 50, "max_tokens": 40}).status_code == 200
    assert client.post("/context/optimize-tool-output", json={"tool_name": "get_payment_details", "payload": {"id": "pay_004", "amount": 49, "debug_information": {"x": 1}}}).status_code == 200
    assert client.post("/context/evaluate").status_code == 200

    # Protected endpoints require valid bearer token
    assert client.post("/context/assemble", json={"user_request": "hi"}).status_code == 401
    assert client.post("/context/retrieve-memory", json={"query": "billing"}).status_code == 401
    assert client.post("/context/compact", json={"messages": [], "customer_id": "cust_001"}).status_code == 401

    tok = make_dev_token(customer_id="cust_001", scopes=["customer:read"])
    headers = {"Authorization": f"Bearer {tok}"}

    # Cross-customer compaction denied
    assert client.post("/context/compact", headers=headers, json={"messages": [], "customer_id": "cust_002"}).status_code == 403

    r_asm = client.post(
        "/context/assemble",
        headers=headers,
        json={"user_request": "Was I charged twice?", "conversation": ["cust_001 payment issue"]},
    )
    assert r_asm.status_code == 200
    assert r_asm.json()["budget_report"]["total_used"] > 0
