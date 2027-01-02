"""Context compaction for long-running LangGraph agents (never mutates authoritative state)."""

from __future__ import annotations

from typing import Any

from context_engineering.context_offloading import ContextOffloadStore
from context_engineering.schemas import StructuredConversationSummary
from context_engineering.sliding_window import trim_last_n_messages
from context_engineering.summarization import summarize_conversation
from context_engineering.tokenizer import count_tokens


def compact_agent_context(
    messages: list[dict[str, Any]],
    *,
    customer_id: str,
    max_tokens: int,
    preserve_recent_messages: int = 4,
    previous_summary: StructuredConversationSummary | None = None,
    task_state: dict[str, Any] | None = None,
    offload_store: ContextOffloadStore | None = None,
    large_output_threshold_tokens: int = 120,
) -> dict[str, Any]:
    """Compact older conversation/tool outputs while preserving task state & approvals."""
    before_tokens = sum(count_tokens(m).tokens for m in messages)
    offload_refs: list[dict[str, Any]] = []

    # Step 1: Offload oversized tool outputs outside the prompt
    processed: list[dict[str, Any]] = []
    for m in messages:
        if m.get("role") == "tool" and offload_store is not None and count_tokens(m).tokens > large_output_threshold_tokens:
            ref = offload_store.store(
                content=str(m.get("content", "")),
                source=str(m.get("name", "tool_output")),
                customer_id=customer_id,
            )
            offload_refs.append(ref.model_dump())
            processed.append(
                {
                    **m,
                    "content": f"[OFFLOADED ref_id={ref.ref_id} chars={ref.char_length} preview={ref.preview[:120]}]",
                }
            )
        else:
            processed.append(m)

    current_tokens = sum(count_tokens(m).tokens for m in processed)
    compacted = False
    summary = previous_summary
    recent = processed

    # Step 2: Summarize older messages if still over budget
    if current_tokens > max_tokens and len(processed) > preserve_recent_messages:
        recent = trim_last_n_messages(processed, preserve_recent_messages)
        older_count = len(processed) - len(recent)
        older = processed[:older_count]
        summary = summarize_conversation(older, previous_summary=previous_summary, customer_id=customer_id)
        compacted = True

    after_tokens = sum(count_tokens(m).tokens for m in recent) + (count_tokens(summary.model_dump()).tokens if summary else 0)

    # Step 3: Preserve authoritative workflow state verbatim (never overwrite from LLM summary!)
    preserved_state = dict(task_state or {})
    return {
        "compacted": compacted or bool(offload_refs),
        "tokens_before": before_tokens,
        "tokens_after": after_tokens,
        "summary": summary.model_dump() if summary else None,
        "recent_messages": recent,
        "offload_refs": offload_refs,
        "preserved_state": preserved_state,
        "state_keys_preserved": sorted(preserved_state.keys()),
    }
