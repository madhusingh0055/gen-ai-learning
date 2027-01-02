"""Agent Card schema and field validation tests (official a2a-sdk v1.0 protobuf models)."""

from __future__ import annotations

from a2a.types import AgentCard

from a2a_service.billing.card import build_billing_agent_card
from a2a_service.demos.hello_agent import build_greeting_agent_card
from a2a_service.refund.card import build_refund_agent_card
from a2a_service.supervisor.discovery import card_to_summary, find_skill


def test_agent_cards_valid_schema_and_skills() -> None:
    greeting = build_greeting_agent_card()
    billing = build_billing_agent_card()
    refund = build_refund_agent_card()

    for card in (greeting, billing, refund):
        assert isinstance(card, AgentCard)
        assert card.name
        assert card.version == "1.0.0"
        assert len(card.supported_interfaces) == 1
        assert card.supported_interfaces[0].protocol_version == "1.0"
        assert len(card.skills) >= 1
        summary = card_to_summary(card)
        assert summary["streaming"] is True

    assert find_skill(billing, skill_id="payment_investigation") is True
    assert find_skill(billing, tag="billing") is True
    assert find_skill(billing, skill_id="nonexistent") is False
    assert find_skill(refund, skill_id="refund_eligibility") is True
