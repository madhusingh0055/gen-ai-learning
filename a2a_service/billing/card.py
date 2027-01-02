"""Official A2A v1.0 Agent Card for CloudDesk Billing Agent."""

from __future__ import annotations

from a2a.client.client_factory import TransportProtocol
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill
from a2a.utils.constants import PROTOCOL_VERSION_CURRENT

from a2a_service.common.config import BILLING_AGENT_URL


def build_billing_agent_card(url: str = BILLING_AGENT_URL) -> AgentCard:
    return AgentCard(
        name="CloudDesk Billing Agent",
        description="Investigates customer payment status, payment history, and duplicate charges using Billing MCP tools.",
        version="1.0.0",
        supported_interfaces=[
            AgentInterface(
                url=url.rstrip("/") + "/",
                protocol_binding=TransportProtocol.JSONRPC,
                protocol_version=PROTOCOL_VERSION_CURRENT,
            )
        ],
        capabilities=AgentCapabilities(streaming=True, push_notifications=False),
        default_input_modes=["text/plain", "application/json"],
        default_output_modes=["text/plain", "application/json"],
        skills=[
            AgentSkill(
                id="payment_investigation",
                name="Payment Investigation",
                description="Retrieve payment history or payment details and identify duplicate charges.",
                tags=["billing", "payments", "duplicate_payment"],
                examples=[
                    "Investigate duplicate payments for customer cust_001.",
                    "Check payment pay_004 for customer cust_001.",
                ],
            ),
            AgentSkill(
                id="long_running_billing_audit",
                name="Long-Running Billing Audit",
                description="Multi-stage read-only billing analysis with streaming status updates and cancellation.",
                tags=["billing", "audit", "streaming"],
                examples=["Analyze customer cust_001 payment history for duplicate transactions."],
            ),
        ],
    )
