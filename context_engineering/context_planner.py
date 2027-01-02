"""ContextPlanner selecting task-specific, isolated context per specialist agent."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ContextPlan(BaseModel):
    agent_id: str
    include_conversation: bool = True
    include_memory: bool = True
    include_retrieval: bool = True
    include_tools: bool = True
    allowed_categories: list[str] = Field(default_factory=list)
    allowed_tool_prefixes: list[str] = Field(default_factory=list)
    max_history_messages: int = 6


_AGENT_PLANS: dict[str, ContextPlan] = {
    "billing_agent": ContextPlan(
        agent_id="billing_agent",
        include_conversation=False,  # Isolate: only payment-related context!
        include_memory=True,
        include_retrieval=False,
        include_tools=True,
        allowed_categories=["billing", "payment"],
        allowed_tool_prefixes=["get_payment", "get_customer_details"],
        max_history_messages=2,
    ),
    "refund_agent": ContextPlan(
        agent_id="refund_agent",
        include_conversation=False,
        include_memory=True,
        include_retrieval=True,
        include_tools=True,
        allowed_categories=["refund", "billing"],
        allowed_tool_prefixes=["get_refund", "get_customer_refunds", "get_payment_details"],
        max_history_messages=2,
    ),
    "technical_agent": ContextPlan(
        agent_id="technical_agent",
        include_conversation=True,
        include_memory=True,
        include_retrieval=True,
        include_tools=True,
        allowed_categories=["technical", "troubleshooting", "security", "account"],
        allowed_tool_prefixes=["search_", "get_customer_details"],
        max_history_messages=4,
    ),
    "supervisor": ContextPlan(
        agent_id="supervisor",
        include_conversation=True,
        include_memory=True,
        include_retrieval=True,
        include_tools=True,
        allowed_categories=["billing", "refund", "account", "technical", "general"],
        allowed_tool_prefixes=[],
        max_history_messages=8,
    ),
}


def plan_context_for_agent(agent_id: str, task_objective: str) -> ContextPlan:
    base = _AGENT_PLANS.get(agent_id, _AGENT_PLANS["supervisor"])
    return base.model_copy(deep=True)
