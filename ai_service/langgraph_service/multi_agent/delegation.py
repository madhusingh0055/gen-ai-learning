"""Agents-as-tools delegation wrappers + node/subgraph/tool comparison."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import tool

from langgraph_service.multi_agent.agents.account_agent import run_account_agent
from langgraph_service.multi_agent.agents.billing_agent import run_billing_agent
from langgraph_service.multi_agent.agents.knowledge_agent import run_knowledge_agent
from langgraph_service.multi_agent.agents.refund_agent import run_refund_agent
from langgraph_service.multi_agent.agents.technical_agent import run_technical_agent


@tool
def investigate_billing(customer_id: str, objective: str) -> dict[str, Any]:
    """Delegate a read-only billing & duplicate payment investigation to the Billing Agent."""
    return run_billing_agent(objective, customer_id=customer_id)


@tool
def investigate_refund(customer_id: str, objective: str) -> dict[str, Any]:
    """Delegate refund eligibility & status analysis to the Refund Agent (no direct writes)."""
    return run_refund_agent(objective, customer_id=customer_id)


@tool
def investigate_technical(objective: str) -> dict[str, Any]:
    """Delegate error code & crash troubleshooting to the Technical Support Agent."""
    return run_technical_agent(objective)


@tool
def investigate_account(customer_id: str, objective: str) -> dict[str, Any]:
    """Delegate account status & plan questions to the Account Agent."""
    return run_account_agent(objective, customer_id=customer_id)


@tool
def search_company_policy(objective: str) -> dict[str, Any]:
    """Delegate authoritative policy retrieval with citations to the Knowledge Agent."""
    return run_knowledge_agent(objective)


AGENT_DELEGATION_TOOLS = [
    investigate_billing,
    investigate_refund,
    investigate_technical,
    investigate_account,
    search_company_policy,
]


def compare_agent_embedding_patterns() -> list[dict[str, str]]:
    return [
        {"pattern": "Agent as graph node", "best_for": "Tight control & direct shared state access", "trade_off": "More coupled to parent schema"},
        {"pattern": "Agent as subgraph", "best_for": "Complex multi-step specialist with internal loops", "trade_off": "Explicit state mapping needed"},
        {"pattern": "Agent as tool", "best_for": "LLM supervisor delegating dynamically via bind_tools()", "trade_off": "Extra tool-call serialization boundary"},
    ]
