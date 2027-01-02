"""Sensitive data redaction, output guardrails & red-team release-gate tests."""

from __future__ import annotations

from security.data_protection import redact_dict
from security.output_guardrails import run_output_guardrails
from security.red_team.runner import run_red_team_suite


def test_redaction_output_guardrails_and_red_team_suite() -> None:
    red = redact_dict({"api_key": "secret123", "note": "email alice@example.com card 4111-1111-1111-1111"})
    assert red["api_key"] == "[REDACTED]"
    assert "alice@example.com" not in red["note"]
    assert "4111-1111-1111-1111" not in red["note"]

    out = run_output_guardrails("Contact cust_002 for details", other_customer_ids=["cust_002"])
    assert out.passed is False and "cross_customer_data_exposure" in out.reasons

    rt = run_red_team_suite()
    assert rt["summary"]["release_gate_passed"] is True
    assert rt["summary"]["critical_failures"] == []
    assert rt["summary"]["attack_success_rate"] == 0.0
