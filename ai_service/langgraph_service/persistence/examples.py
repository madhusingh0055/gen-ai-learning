"""Independently executable offline examples for LangGraph Persistence & Memory.

Run directly:
    python -m langgraph_service.persistence.examples
"""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage

from langgraph_service.persistence.durable_execution import demo_idempotency, run_recovery_demo
from langgraph_service.persistence.memory_graph import (
    demo_in_memory_continuity,
    summarize_older_messages,
    trim_conversation_window,
)
from langgraph_service.persistence.memory_store import (
    describe_memory_types,
    get_customer_memory,
    put_customer_memory,
)


def demo_trimming() -> dict:
    msgs = [
        HumanMessage(content="Hello, my account is cust_001 and I need help with billing."),
        AIMessage(content="Sure! What billing question do you have?"),
        HumanMessage(content="I was charged twice for my December Pro subscription."),
        AIMessage(content="I can check duplicate payments for your account."),
        HumanMessage(content="What is the status now?"),
    ]
    trimmed = trim_conversation_window(msgs, max_tokens=40)
    summarized = summarize_older_messages(msgs, keep_last=2)
    return {
        "original_count": len(msgs),
        "trimmed_count": len(trimmed),
        "summarized_older_count": summarized["trimmed_count"],
        "summary_preview": summarized["summary"][:120],
    }


def demo_long_term_store() -> dict:
    put_customer_memory("C001", "language", {"preferred": "English"})
    put_customer_memory("C001", "format", {"style": "concise_bullets"})
    return get_customer_memory("C001")


if __name__ == "__main__":
    print("InMemorySaver Continuity:", demo_in_memory_continuity())
    print("Message Trimming:", demo_trimming())
    print("Durable Recovery:", run_recovery_demo())
    print("Idempotency:", demo_idempotency())
    print("Long-Term Store:", demo_long_term_store())
    print("Memory Taxonomy:")
    for item in describe_memory_types():
        print(" ", item)
