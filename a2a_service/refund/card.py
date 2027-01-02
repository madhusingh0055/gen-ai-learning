"""Official A2A v1.0 Agent Card for CloudDesk Refund Agent."""

from __future__ import annotations

from a2a.client.client_factory import TransportProtocol
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill
from a2a.utils.constants import PROTOCOL_VERSION_CURRENT

from a2a_service.common.config import REFUND_AGENT_URL


def build_refund_agent_card(url: str = REFUND_AGENT_URL) -> AgentCard:
    return AgentCard(
        name="CloudDesk Refund Agent",
        description="Evaluates refund eligibility, checks existing refund requests, and cites policy://refunds. Never executes real financial refunds.",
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
                id="refund_eligibility",
                name="Refund Eligibility Evaluation",
                description="Evaluate refund eligibility using verified payment evidence, refund history, and policy://refunds.",
                tags=["refund", "eligibility", "policy"],
                examples=["Evaluate refund eligibility for duplicate payments on customer cust_001."],
            ),
            AgentSkill(
                id="refund_status",
                name="Refund Status Lookup",
                description="Retrieve existing refund records and processing status (read-only).",
                tags=["refund", "status"],
                examples=["Check refund status for customer cust_001."],
            ),
        ],
    )
