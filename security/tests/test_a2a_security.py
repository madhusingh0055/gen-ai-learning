"""A2A security tests (URL allowlist, task ownership, secret redaction)."""

from __future__ import annotations

from security.a2a_security import validate_incoming_a2a_message


def test_a2a_security_checks() -> None:
    assert validate_incoming_a2a_message(
        sender_url="https://evil.example.com/", task_owner_customer_id="cust_001", claimed_customer_id="cust_001", payload_text="hi"
    )["accepted"] is False

    assert validate_incoming_a2a_message(
        sender_url="http://127.0.0.1:8101/", task_owner_customer_id="cust_001", claimed_customer_id="cust_002", payload_text="hi"
    )["accepted"] is False

    ok = validate_incoming_a2a_message(
        sender_url="http://127.0.0.1:8101/",
        task_owner_customer_id="cust_001",
        claimed_customer_id="cust_001",
        payload_text="Verified duplicate pay_004.",
        payload_meta={"authorization": "Bearer secret-token"},
    )
    assert ok["accepted"] is True
    assert ok["sanitized_meta"]["authorization"] == "[REDACTED]"
    assert "<UNTRUSTED_DATA" in ok["fenced_message"]
