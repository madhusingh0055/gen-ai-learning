"""Supervisor Agent definition and default registry builder."""

from __future__ import annotations

from langgraph_service.multi_agent.agents.account_agent import ACCOUNT_DEF, run_account_agent
from langgraph_service.multi_agent.agents.billing_agent import BILLING_DEF, run_billing_agent
from langgraph_service.multi_agent.agents.escalation_agent import ESCALATION_DEF, run_escalation_agent
from langgraph_service.multi_agent.agents.knowledge_agent import KNOWLEDGE_DEF, run_knowledge_agent
from langgraph_service.multi_agent.agents.refund_agent import REFUND_DEF, run_refund_agent
from langgraph_service.multi_agent.agents.technical_agent import TECHNICAL_DEF, run_technical_agent
from langgraph_service.multi_agent.agents.verification_agent import VERIFICATION_DEF, run_verification_agent
from langgraph_service.multi_agent.registry import AgentRegistry
from langgraph_service.multi_agent.schemas import AgentDefinition

SUPERVISOR_DEF = AgentDefinition(
    agent_id="supervisor",
    name="Supervisor Agent",
    description="Coordinates specialist delegation, tracks completion, and synthesizes final responses.",
    capabilities=["orchestration", "delegation", "synthesis"],
    allowed_tools=[],
    max_iterations=8,
)


def build_default_registry() -> AgentRegistry:
    reg = AgentRegistry()
    reg.register(SUPERVISOR_DEF)
    reg.register(BILLING_DEF, run_billing_agent)
    reg.register(REFUND_DEF, run_refund_agent)
    reg.register(TECHNICAL_DEF, run_technical_agent)
    reg.register(ACCOUNT_DEF, run_account_agent)
    reg.register(KNOWLEDGE_DEF, run_knowledge_agent)
    reg.register(VERIFICATION_DEF, run_verification_agent)
    reg.register(ESCALATION_DEF, run_escalation_agent)
    return reg
