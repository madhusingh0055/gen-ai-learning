"""Shared, isolated, and hybrid multi-agent state definitions with safe reducers."""

from __future__ import annotations

from operator import add
from typing import Annotated, Any

from langgraph.graph import MessagesState


def merge_agent_results(
    existing: dict[str, dict[str, Any]] | None,
    incoming: dict[str, dict[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    """Prevent unrelated specialists from overwriting each other's results."""
    merged = {**(existing or {}), **(incoming or {})}
    return dict(sorted(merged.items(), key=lambda kv: kv[0]))


def merge_unique_refs(
    existing: list[str] | None,
    incoming: list[str] | None,
) -> list[str]:
    out = list(existing or [])
    for item in incoming or []:
        if item and item not in out:
            out.append(item)
    return out


class MultiAgentState(MessagesState):
    """Hybrid shared state (default): shares objectives/results, isolates scratch context."""

    objective: str
    customer_id: str | None
    thread_id: str | None
    active_agent: str
    pending_tasks: list[dict[str, Any]]
    completed_tasks: Annotated[list[dict[str, Any]], add]
    agent_messages: Annotated[list[dict[str, Any]], add]
    evidence_refs: Annotated[list[str], merge_unique_refs]
    agent_results: Annotated[dict[str, dict[str, Any]], merge_agent_results]
    verification_feedback: dict[str, Any]
    pending_approvals: Annotated[list[dict[str, Any]], add]
    handoff_count: int
    handoff_history: Annotated[list[str], add]
    iteration: int
    final_response: str
    status: str
    execution_trace: Annotated[list[dict[str, Any]], add]


def compare_state_isolation_modes() -> dict[str, Any]:
    """Educational summary comparing shared, isolated, and hybrid multi-agent state."""
    return {
        "shared": {
            "description": "All agents read/write common state fields directly.",
            "risk": "Context explosion and accidental field overwrites without reducers.",
        },
        "isolated": {
            "description": "Each specialist runs private internal state and returns only a summary.",
            "trade_off": "Clean separation; requires explicit mapping wrappers.",
        },
        "hybrid_default": {
            "description": "Shares objective, evidence refs & structured results; keeps local tool traces private.",
            "benefit": "Balances traceability with low token consumption.",
        },
    }
