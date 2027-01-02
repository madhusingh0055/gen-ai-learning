"""Common reusable agent state schema across all 10 advanced architectures."""

from __future__ import annotations

from operator import add
from typing import Annotated, Any

from langgraph.graph import MessagesState


class AgentArchitectureState(MessagesState):
    """Shared state carrying objective, plan, task statuses, evidence, and feedback."""

    original_request: str
    objective: str
    customer_id: str | None
    architecture: str
    execution_plan: dict[str, Any]
    pending_tasks: list[dict[str, Any]]
    completed_tasks: list[dict[str, Any]]
    failed_tasks: list[dict[str, Any]]
    tool_results: Annotated[list[dict[str, Any]], add]
    evidence: Annotated[list[dict[str, Any]], add]
    candidate_answer: str
    evaluation_feedback: dict[str, Any]
    previous_attempts: Annotated[list[str], add]
    plan_versions: Annotated[list[dict[str, Any]], add]
    iteration: int
    budget_summary: dict[str, Any]
    pending_approvals: list[dict[str, Any]]
    final_answer: str
    status: str
    execution_trace: Annotated[list[dict[str, Any]], add]
