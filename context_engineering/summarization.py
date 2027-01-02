"""Structured incremental conversation summarization preserving verified facts & provenance."""

from __future__ import annotations

import re
from typing import Any, Callable

from context_engineering.schemas import StructuredConversationSummary

_ID_RE = re.compile(r"\b(cust_[A-Za-z0-9_-]+|pay_[A-Za-z0-9_-]+|ref_[A-Za-z0-9_-]+|tkt_[A-Za-z0-9_-]+|PAY-\d+|C\d{3,})\b", re.IGNORECASE)
_POLICY_RE = re.compile(r"policy://[A-Za-z0-9_-]+")


def summarize_messages_deterministic(
    messages: list[dict[str, Any]],
    *,
    previous_summary: StructuredConversationSummary | None = None,
    customer_id: str | None = None,
) -> StructuredConversationSummary:
    """Build or incrementally update a StructuredConversationSummary without losing facts."""
    base = previous_summary.model_copy(deep=True) if previous_summary else StructuredConversationSummary(customer_id=customer_id)
    new_version = (previous_summary.version + 1) if previous_summary else 1

    facts = list(base.confirmed_facts)
    claims = list(base.unverified_claims)
    completed = list(base.completed_actions)
    pending = list(base.pending_actions)
    questions = list(base.open_questions)
    decisions = list(base.important_decisions)
    refs = list(base.evidence_refs)
    constraints = list(base.constraints)
    approval_status = base.approval_status
    objective = base.user_objective

    for m in messages:
        role = str(m.get("role", ""))
        text = str(m.get("content", "")).strip()
        if not text:
            continue
        lower = text.lower()
        for ref in _ID_RE.findall(text) + _POLICY_RE.findall(text):
            if ref not in refs:
                refs.append(ref)

        if role == "user":
            if not objective:
                objective = text[:200]
            if "?" in text and text[:160] not in questions:
                questions.append(text[:160])
            # User assertions are kept as unverified claims until confirmed by tools/records!
            if any(k in lower for k in ("charged twice", "already paid", "promised refund")):
                claim = f"User claimed: {text[:160]}"
                if claim not in claims:
                    claims.append(claim)
            if "do not" in lower or "never" in lower:
                c = text[:160]
                if c not in constraints:
                    constraints.append(c)

        elif role == "tool":
            fact = f"Verified tool result: {text[:220]}"
            if fact not in facts:
                facts.append(fact)

        elif role == "assistant":
            if "approval required" in lower or "pending approval" in lower:
                approval_status = "pending_approval"
                act = "Human approval required before executing refund write."
                if act not in pending:
                    pending.append(act)
            if "completed" in lower or "verified" in lower:
                act = text[:180]
                if act not in completed:
                    completed.append(act)
            if "decision" in lower or "eligible" in lower:
                d = text[:180]
                if d not in decisions:
                    decisions.append(d)

    return StructuredConversationSummary(
        version=new_version,
        customer_id=customer_id or base.customer_id,
        user_objective=objective,
        confirmed_facts=facts[-20:],
        unverified_claims=claims[-10:],
        completed_actions=completed[-10:],
        pending_actions=pending[-10:],
        open_questions=questions[-10:],
        important_decisions=decisions[-10:],
        evidence_refs=refs[-30:],
        approval_status=approval_status,
        constraints=constraints[-10:],
        source_message_count=base.source_message_count + len(messages),
        provenance_note="derived_summary_not_authoritative_state",
    )


def summarize_conversation(
    messages: list[dict[str, Any]],
    *,
    previous_summary: StructuredConversationSummary | None = None,
    customer_id: str | None = None,
    llm_summarizer: Callable[[list[dict[str, Any]], StructuredConversationSummary | None], StructuredConversationSummary] | None = None,
) -> StructuredConversationSummary:
    if llm_summarizer is not None:
        return llm_summarizer(messages, previous_summary)
    return summarize_messages_deterministic(messages, previous_summary=previous_summary, customer_id=customer_id)
