"""Inference parsing, fallback & FastAPI /fine-tuning/* endpoint tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from fine_tuning.inference.api import create_fine_tuning_app
from fine_tuning.inference.generator import classify_message_local, parse_json_prediction


def test_parse_json_prediction_and_invalid_json() -> None:
    ok, errs = parse_json_prediction('{"category":"refund","priority":"medium","requires_human":false}')
    assert ok is not None and ok.category == "refund" and errs == []

    bad, errs2 = parse_json_prediction("{broken json")
    assert bad is None and len(errs2) == 1


def test_local_inference_and_fastapi_endpoints() -> None:
    res = classify_message_local("My payment was deducted twice and I need a refund.")
    assert res.prediction is not None
    assert res.prediction.category == "billing"
    assert res.prediction.priority == "high"

    empty = classify_message_local("   ")
    assert empty.prediction is None and empty.validation_errors

    client = TestClient(create_fine_tuning_app())
    assert client.get("/fine-tuning/health").status_code == 200
    assert client.get("/fine-tuning/models").json()["models"]["cpu_tiny_baseline"]
    r_cls = client.post("/fine-tuning/classify", json={"message": "Someone unauthorized accessed my account!"})
    assert r_cls.status_code == 200
    assert r_cls.json()["prediction"]["requires_human"] is True
