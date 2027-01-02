"""Multi-agent context isolation & MCP/A2A context scoping helper."""

from __future__ import annotations

from typing import Any

from context_engineering.context_planner import plan_context_for_agent
from context_engineering.schemas import ContextItem
from context_engineering.security import sanitize_context_item
from context_engineering.tokenizer import count_tokens


def build_isolated_agent_context(
    agent_id: str,
    *,
    task_objective: str,
    customer_id: str,
    full_conversation: list[ContextItem],
    retrieval_items: list[ContextItem],
    tool_items: list[ContextItem],
    memory_items: list[ContextItem],
) -> dict[str, Any]:
    """Select only task-specific, customer-authorized context for a specialist agent."""
    plan = plan_context_for_agent(agent_id, task_objective)
    allowed_cats = set(plan.allowed_categories)

    selected: list[ContextItem] = []
    if plan.include_conversation:
        selected.extend(full_conversation[-plan.max_history_messages:])
    if plan.include_memory:
        selected.extend(memory_items)
    if plan.include_retrieval:
        for it in retrieval_items:
            cat = str(it.metadata.get("category", "")).lower()
            if not allowed_cats or not cat or cat in allowed_cats:
                selected.append(it)
    if plan.include_tools:
        for it in tool_items:
            tname = str(it.metadata.get("tool_name", "")).lower()
            if not plan.allowed_tool_prefixes or not tname or any(tname.startswith(p) for p in plan.allowed_tool_prefixes):
                selected.append(it)

    sanitized = [sanitize_context_item(it, expected_customer_id=customer_id) for it in selected]
    shared_all = full_conversation + retrieval_items + tool_items + memory_items
    shared_tokens = sum(count_tokens(it.content).tokens for it in shared_all)
    isolated_tokens = sum(count_tokens(it.content).tokens for it in sanitized)
    return {
        "agent_id": agent_id,
        "customer_id": customer_id,
        "items": sanitized,
        "isolated_tokens": isolated_tokens,
        "shared_context_tokens": shared_tokens,
        "tokens_saved": max(0, shared_tokens - isolated_tokens),
    }


def build_a2a_handoff_context(
    *,
    task_id: str,
    context_id: str,
    customer_id: str,
    verified_evidence: list[dict[str, Any]],
) -> dict[str, Any]:
    """Construct minimal A2A handoff payload (no credentials, system prompts, or full chat history)."""
    return {
        "task_id": task_id,
        "context_id": context_id,
        "customer_id": customer_id,
        "evidence": verified_evidence,
        "includes_credentials": False,
        "includes_system_prompt": False,
        "includes_full_history": False,
    }
