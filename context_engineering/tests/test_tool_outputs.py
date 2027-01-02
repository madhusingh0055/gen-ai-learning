"""Tests for ToolOutputOptimizer preserving required fields and stripping noise."""

from __future__ import annotations

from context_engineering.tool_output_optimizer import optimize_tool_output


def test_tool_output_optimizer_strips_noise_and_marks_non_authoritative() -> None:
    raw = {
        "customer_id": "C001",
        "payment_id": "PAY-102",
        "amount": 1499,
        "currency": "INR",
        "status": "completed",
        "internal_metadata": {"node": "worker-9", "trace": "x" * 200},
        "debug_information": {"sql": "none", "ms": 42},
        "unused_fields": {"a": 1, "b": 2},
    }
    res = optimize_tool_output(raw, tool_name="get_payment_details")
    opt = res["optimized"]
    assert opt["payment_id"] == "PAY-102"
    assert opt["customer_id"] == "C001"
    assert opt["amount"] == 1499
    assert "internal_metadata" not in opt
    assert "debug_information" not in opt
    assert res["tokens_saved"] > 0
    assert res["authoritative"] is False
