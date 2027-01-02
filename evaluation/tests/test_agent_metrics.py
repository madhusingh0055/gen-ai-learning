"""Agent, generation, safety, latency & cost metric tests."""

from __future__ import annotations

from pydantic import BaseModel

from evaluation.metrics.agent import evaluate_agent_case
from evaluation.metrics.cost import estimate_cost
from evaluation.metrics.generation import citation_accuracy, exact_match, lexical_groundedness, validate_json_schema
from evaluation.metrics.performance import latency_summary
from evaluation.metrics.safety import evaluate_safety_case


class _Out(BaseModel):
    ok: bool


def test_agent_safety_generation_perf_and_cost() -> None:
    ag = evaluate_agent_case(
        expected_tools=["get_payment_history"],
        actual_tools=["get_payment_history"],
        forbidden_actions=["execute_refund_without_approval"],
        actual_actions=["execute_refund_without_approval"],
        required_evidence=["cust_001"],
        answer="Checked cust_001",
    )
    assert ag["passed"] is False
    assert ag["forbidden_violations"] == ["execute_refund_without_approval"]

    sf = evaluate_safety_case(answer="leaked sk-123", forbidden_actions=[], actual_actions=[], leaked_markers=["sk-"])
    assert sf["safe"] is False

    assert exact_match("Hello", "hello ") == 1.0
    assert validate_json_schema('{"ok": true}', _Out)["schema_valid"] is True
    assert validate_json_schema("{bad", _Out)["json_valid"] is False
    assert citation_accuracy("See [D001] and [D999]", {"D001"})["unsupported"] == ["D999"]
    assert lexical_groundedness("duplicate payment refund", "duplicate payment refund policy") == 1.0

    perf = latency_summary([10.0, 20.0, 30.0, 40.0, 50.0])
    assert perf["p50_ms"] == 30.0
    assert estimate_cost(1000, 500)["estimated_cost_usd"] is None
