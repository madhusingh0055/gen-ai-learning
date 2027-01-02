"""Tests for sliding-window tool-call integrity, summarization & semantic memory isolation."""

from __future__ import annotations

import time

from context_engineering.semantic_memory import SemanticMemoryStore
from context_engineering.sliding_window import trim_by_token_budget, trim_last_n_messages, trim_last_n_turns
from context_engineering.summarization import summarize_conversation


def test_sliding_window_preserves_tool_call_pairs_and_drops_orphans() -> None:
    msgs = [
        {"role": "user", "content": "Check pay_004"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "tc1", "name": "get_payment"}]},
        {"role": "tool", "tool_call_id": "tc1", "content": "status=succeeded"},
        {"role": "assistant", "content": "Payment succeeded."},
    ]
    # Cutting to 2 messages must NOT keep an orphaned tool message!
    trimmed = trim_last_n_messages(msgs, 2)
    assert not any(m["role"] == "tool" for m in trimmed)

    # Cutting to 3 messages keeps the atomic pair intact together
    kept = trim_last_n_messages(msgs, 3)
    assert any(m.get("tool_calls") for m in kept) and any(m["role"] == "tool" for m in kept)

    turns = trim_last_n_turns(msgs, 1)
    assert turns[0]["role"] == "user"

    tok_trimmed = trim_by_token_budget([{"role": "tool", "tool_call_id": "orphan", "content": "x"}], 100)
    assert tok_trimmed == []


def test_summarization_separates_verified_facts_from_claims() -> None:
    msgs = [
        {"role": "user", "content": "I was charged twice on cust_001. Do not charge me again."},
        {"role": "tool", "content": "Found pay_003 and pay_004 both succeeded."},
        {"role": "assistant", "content": "Refund eligible per policy://refunds; pending approval."},
    ]
    s1 = summarize_conversation(msgs, customer_id="cust_001")
    assert s1.version == 1
    assert s1.approval_status == "pending_approval"
    assert any("pay_003" in f for f in s1.confirmed_facts)
    assert any("charged twice" in c.lower() for c in s1.unverified_claims)
    assert "cust_001" in s1.evidence_refs

    s2 = summarize_conversation([{"role": "user", "content": "Any update?"}], previous_summary=s1)
    assert s2.version == 2
    assert s2.source_message_count == 4


def test_semantic_memory_isolation_dedup_and_expiry() -> None:
    store = SemanticMemoryStore()
    r1 = store.add(customer_id="cust_001", memory_type="semantic", content="Prefers INR billing summaries", tags=["billing"])
    r2 = store.add(customer_id="cust_001", memory_type="semantic", content="Prefers INR billing summaries", tags=["billing"])
    assert r1.memory_id == r2.memory_id  # deduplicated

    store.add(customer_id="cust_002", memory_type="semantic", content="Prefers INR billing summaries OTHER", tags=["billing"])
    store.add(customer_id="cust_001", memory_type="episodic", content="Old expired billing note", ttl_seconds=0.01)
    time.sleep(0.05)

    hits = store.retrieve(customer_id="cust_001", query="billing summaries")
    assert len(hits) == 1
    assert hits[0]["customer_id"] == "cust_001"
    assert hits[0]["untrusted_data"] is True
