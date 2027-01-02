"""Token budget allocation, validation, dynamic reallocation & priority truncation."""

from __future__ import annotations

from typing import Any

from context_engineering.config import DEFAULT_CONTEXT_BUDGET, ModelContextProfile
from context_engineering.schemas import BudgetReport, ContextBudget, ContextItem


class ContextOverflowError(Exception):
    """Raised when mandatory/critical context cannot fit inside the configured model limit."""


def build_default_budget(overrides: dict[str, int] | None = None) -> ContextBudget:
    merged = dict(DEFAULT_CONTEXT_BUDGET)
    if overrides:
        merged.update(overrides)
    return ContextBudget(**merged)


def validate_budget_against_model(budget: ContextBudget, profile: ModelContextProfile) -> None:
    if budget.output_reserve < profile.max_output_tokens and budget.output_reserve == 0:
        raise ValueError("output_reserve must be positive when assembling a model request.")
    total = budget.grand_total()
    if total > profile.max_context_tokens:
        raise ValueError(
            f"Allocated budget ({total} tokens incl. output reserve & safety margin) exceeds "
            f"model '{profile.model_id}' limit ({profile.max_context_tokens} tokens)."
        )


def reallocate_budget(budget: ContextBudget, section_usage: dict[str, int]) -> ContextBudget:
    """Shift unused tokens from under-utilized optional sections to pressured sections."""
    sections = ["conversation", "retrieval", "tools", "memory"]
    alloc = {s: getattr(budget, s) for s in sections}
    surplus = 0
    for s in sections:
        used = section_usage.get(s, 0)
        if used < alloc[s]:
            spare = alloc[s] - used
            # Keep at least 10% floor or used amount
            alloc[s] = used + max(0, spare // 10)
            surplus += spare - max(0, spare // 10)

    deficits = [s for s in sections if section_usage.get(s, 0) > alloc[s]]
    if surplus > 0 and deficits:
        share = surplus // len(deficits)
        for s in deficits:
            need = section_usage[s] - alloc[s]
            give = min(need, share)
            alloc[s] += give
            surplus -= give
        # Assign any remainder to the first deficit still needing space
        for s in deficits:
            if surplus <= 0:
                break
            need = section_usage[s] - alloc[s]
            if need > 0:
                give = min(need, surplus)
                alloc[s] += give
                surplus -= give

    return ContextBudget(
        system=budget.system,
        conversation=alloc["conversation"],
        retrieval=alloc["retrieval"],
        tools=alloc["tools"],
        memory=alloc["memory"],
        output_reserve=budget.output_reserve,
        safety_margin=budget.safety_margin,
    )


def enforce_priority_budget(
    items: list[ContextItem],
    budget: ContextBudget,
    profile: ModelContextProfile,
) -> tuple[list[ContextItem], BudgetReport]:
    """Select items respecting section caps and model limit.

    Hard guarantees:
    - NEVER truncates system_trusted / mandatory security instructions.
    - NEVER silently drops critical items (mandatory=True or priority==10).
    - Raises ContextOverflowError if mandatory items alone exceed the limit.
    """
    validate_budget_against_model(budget, profile)

    section_caps: dict[str, int] = {
        "system": budget.system,
        "developer": budget.system,
        "conversation": budget.conversation,
        "summary": budget.conversation,
        "retrieval": budget.retrieval,
        "tools": budget.tools,
        "offload_ref": budget.tools,
        "memory": budget.memory,
        "user": budget.conversation,
    }

    mandatory = [it for it in items if it.mandatory or it.trust_level == "system_trusted" or it.priority >= 10]
    optional = [it for it in items if it not in mandatory]

    mandatory_tokens = sum(it.estimated_tokens for it in mandatory)
    max_input = profile.max_context_tokens - budget.output_reserve - budget.safety_margin
    if mandatory_tokens > max_input:
        raise ContextOverflowError(
            f"Mandatory/critical context ({mandatory_tokens} tokens) exceeds available input budget ({max_input} tokens)."
        )

    kept: list[ContextItem] = list(mandatory)
    dropped: list[str] = []
    warnings: list[str] = []
    used_by_bucket: dict[str, int] = {"system": 0, "conversation": 0, "retrieval": 0, "tools": 0, "memory": 0}

    def _bucket(src: str) -> str:
        if src in ("system", "developer"):
            return "system"
        if src in ("conversation", "summary", "user"):
            return "conversation"
        if src in ("tools", "offload_ref"):
            return "tools"
        if src == "memory":
            return "memory"
        return "retrieval"

    for it in mandatory:
        b = _bucket(it.source)
        used_by_bucket[b] += it.estimated_tokens

    # Sort optional items by priority DESC, relevance DESC, recency DESC
    optional_sorted = sorted(
        optional,
        key=lambda x: (x.priority, x.relevance_score, x.timestamp or 0.0),
        reverse=True,
    )

    total_used = mandatory_tokens
    for it in optional_sorted:
        b = _bucket(it.source)
        cap = getattr(budget, b)
        if used_by_bucket[b] + it.estimated_tokens <= cap and total_used + it.estimated_tokens <= max_input:
            kept.append(it)
            used_by_bucket[b] += it.estimated_tokens
            total_used += it.estimated_tokens
        else:
            dropped.append(it.item_id)

    if dropped:
        warnings.append(f"Dropped {len(dropped)} lower-priority context item(s) to respect token budget.")

    by_section = {
        b: {"allocated": getattr(budget, b), "used": used_by_bucket[b]}
        for b in used_by_bucket
    }
    report = BudgetReport(
        total_allocated=max_input,
        total_used=total_used,
        remaining=max(0, max_input - total_used),
        overflow=bool(dropped),
        by_section=by_section,
        dropped_item_ids=dropped,
        warnings=warnings,
    )
    return kept, report
