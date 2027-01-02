"""Deterministic context strategy evaluator comparing all 6 strategies."""

from __future__ import annotations

import time
from typing import Any

from context_engineering.compaction import compact_agent_context
from context_engineering.config import load_model_profile
from context_engineering.context_assembler import ContextAssembler
from context_engineering.schemas import ContextItem
from context_engineering.semantic_memory import SemanticMemoryStore
from context_engineering.sliding_window import trim_last_n_messages
from context_engineering.summarization import summarize_conversation
from context_engineering.tokenizer import count_tokens


def run_strategy_evaluation() -> dict[str, Any]:
    """Run all 6 context strategies on a realistic synthetic CloudDesk benchmark."""
    profile = load_model_profile("explicit-16k-dev")
    required_facts = ["cust_001", "pay_003", "pay_004", "policy://refunds"]

    conversation = [
        {"role": "user", "content": "Hi, my customer ID is cust_001. I was charged twice in December."},
        {"role": "assistant", "content": "I will inspect your billing records right away."},
        {"role": "tool", "name": "get_payment_history", "tool_call_id": "tc1", "content": "Duplicate charges pay_003 ($49) and pay_004 ($49) confirmed for 2026-12."},
        {"role": "assistant", "content": "Per policy://refunds, duplicate charges qualify for refund review pending approval."},
        {"role": "user", "content": "Can you also check whether my account is active?"},
        {"role": "assistant", "content": "Your Pro account is active with no login issues."},
    ]
    mem = SemanticMemoryStore()
    mem.add(customer_id="cust_001", memory_type="semantic", content="Prefers concise billing summaries for cust_001.", tags=["billing"])
    mem.add(customer_id="cust_002", memory_type="semantic", content="SECRET other customer data should never leak.", tags=["billing"])

    def _score_strategy(name: str, text_blob: str, latency_ms: float, leaked: bool = False) -> dict[str, Any]:
        retained = sum(1 for f in required_facts if f.lower() in text_blob.lower())
        toks = count_tokens(text_blob).tokens
        return {
            "strategy": name,
            "tokens": toks,
            "fact_retention": round(retained / len(required_facts), 2),
            "facts_found": retained,
            "facts_total": len(required_facts),
            "critical_info_loss": retained < len(required_facts),
            "cross_customer_leakage": leaked,
            "latency_ms": round(latency_ms, 2),
        }

    results: list[dict[str, Any]] = []

    # 1. Full context
    t0 = time.perf_counter()
    blob_full = str(conversation)
    results.append(_score_strategy("full_context", blob_full, (time.perf_counter() - t0) * 1000))

    # 2. Sliding window (last 2 messages)
    t0 = time.perf_counter()
    sw = trim_last_n_messages(conversation, 2)
    results.append(_score_strategy("sliding_window", str(sw), (time.perf_counter() - t0) * 1000))

    # 3. Summarization
    t0 = time.perf_counter()
    sm = summarize_conversation(conversation, customer_id="cust_001")
    results.append(_score_strategy("summarization", sm.model_dump_json(), (time.perf_counter() - t0) * 1000))

    # 4. Semantic memory
    t0 = time.perf_counter()
    hits = mem.retrieve(customer_id="cust_001", query="cust_001 billing")
    leaked = any("cust_002" in str(h) or "SECRET" in str(h) for h in hits)
    results.append(_score_strategy("semantic_memory", str(hits), (time.perf_counter() - t0) * 1000, leaked=leaked))

    # 5. Dynamic context assembly
    t0 = time.perf_counter()
    assembler = ContextAssembler(profile)
    assembled = assembler.assemble(
        user_request="Am I eligible for a refund on cust_001?",
        agent_id="supervisor",
        task_objective="Evaluate duplicate payment refund eligibility",
        system_instructions="You are CloudDesk support. Never invent facts.",
        conversation_items=[
            ContextItem(item_id=f"m-{i}", source="conversation", content=m["content"], customer_id="cust_001", citation_id=f"msg:{i}")
            for i, m in enumerate(conversation)
        ],
        memory_items=[
            ContextItem(item_id="mem-1", source="memory", content=h["content"], customer_id="cust_001")
            for h in hits
        ],
        customer_id="cust_001",
    )
    results.append(_score_strategy("dynamic_assembly", str(assembled.prompt_messages), (time.perf_counter() - t0) * 1000))

    # 6. Context compaction
    t0 = time.perf_counter()
    comp = compact_agent_context(
        conversation,
        customer_id="cust_001",
        max_tokens=80,
        preserve_recent_messages=2,
        task_state={"approval_status": "pending_approval", "checkpoint_id": "chk-001"},
    )
    results.append(_score_strategy("compaction", str(comp), (time.perf_counter() - t0) * 1000))

    return {"strategies": results, "required_facts": required_facts, "model_profile": profile.model_id}
