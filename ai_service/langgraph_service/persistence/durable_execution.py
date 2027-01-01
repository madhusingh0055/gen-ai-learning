"""Durable execution recovery demo + idempotency fundamentals (read-only).

Key concepts for learning:
- Durable execution:
  - With a persistent checkpointer, if node 4 fails after nodes 1-3 finish,
    re-invoking `graph.invoke(None, config)` resumes straight at node 4 without
    re-running completed supersteps!
- Durability modes in LangGraph:
  - Checkpointing saves at superstep boundaries (`sync`, `async`, or `exit`
    where supported by the installed runtime).
- Idempotency:
  - Checkpointing alone does NOT guarantee exactly-once external side effects!
  - Always attach deterministic **idempotency keys** so retried/replayed
    operations detect duplicates instead of charging or refunding twice.
"""

from __future__ import annotations

import hashlib
from operator import add
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph


class RecoveryState(TypedDict, total=False):
    query: str
    intent: str
    docs: list[str]
    customer: dict[str, Any]
    answer: str
    execution_trace: Annotated[list[str], add]


def run_recovery_demo(
    *,
    thread_id: str = "recovery-demo-001",
    query: str = "Check duplicate payment refund for cust_001",
    checkpointer: Any = None,
) -> dict[str, Any]:
    """Demonstrate controlled failure after intermediate steps and seamless resume."""
    from langgraph_service.persistence.checkpointer import create_in_memory_checkpointer

    saver = checkpointer if checkpointer is not None else create_in_memory_checkpointer()
    should_fail = {"flag": True}

    def classify(state: RecoveryState) -> dict[str, Any]:
        return {"intent": "refund", "execution_trace": ["classify"]}

    def retrieve(state: RecoveryState) -> dict[str, Any]:
        return {"docs": ["D001: Duplicate charges qualify for refund."], "execution_trace": ["retrieve"]}

    def fetch_customer(state: RecoveryState) -> dict[str, Any]:
        return {"customer": {"id": "cust_001", "plan": "pro"}, "execution_trace": ["fetch_customer"]}

    def generate(state: RecoveryState) -> dict[str, Any]:
        if should_fail["flag"]:
            raise RuntimeError("Simulated transient failure right before generate!")
        return {
            "answer": f"Resolved {state.get('intent')} for {state.get('customer', {}).get('id')} using {state.get('docs', [''])[0]}",
            "execution_trace": ["generate"],
        }

    b = StateGraph(RecoveryState)
    b.add_node("classify", classify)
    b.add_node("retrieve", retrieve)
    b.add_node("fetch_customer", fetch_customer)
    b.add_node("generate", generate)
    b.add_edge(START, "classify")
    b.add_edge("classify", "retrieve")
    b.add_edge("retrieve", "fetch_customer")
    b.add_edge("fetch_customer", "generate")
    b.add_edge("generate", END)
    graph = b.compile(checkpointer=saver)

    config = {"configurable": {"thread_id": thread_id}}
    failure_msg = None
    try:
        graph.invoke({"query": query, "execution_trace": []}, config=config)
    except RuntimeError as exc:
        failure_msg = str(exc)

    mid_snap = graph.get_state(config)
    completed_before_failure = list(mid_snap.values.get("execution_trace", []))
    next_before_resume = list(mid_snap.next or ())

    # Clear failure and resume from saved checkpoint using invoke(None, config)
    should_fail["flag"] = False
    resumed = graph.invoke(None, config=config)
    final_trace = list(resumed.get("execution_trace", []))

    return {
        "thread_id": thread_id,
        "injected_failure": failure_msg,
        "completed_before_failure": completed_before_failure,
        "next_before_resume": next_before_resume,
        "final_trace": final_trace,
        "steps_reexecuted": final_trace.count("classify") > 1 or final_trace.count("retrieve") > 1,
        "answer": resumed.get("answer"),
        "note": "Only the failed `generate` node ran on resume; classify/retrieve/fetch_customer were NOT re-run.",
    }


def make_idempotency_key(customer_id: str, payment_id: str, operation: str) -> str:
    raw = f"{customer_id.strip()}:{payment_id.strip()}:{operation.strip().lower()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def demo_idempotency() -> dict[str, Any]:
    """Simulated ledger showing why retries require idempotency keys (no real writes!)."""
    ledger: dict[str, dict[str, Any]] = {}

    def simulated_refund_op(customer_id: str, payment_id: str) -> dict[str, Any]:
        key = make_idempotency_key(customer_id, payment_id, "refund_request")
        if key in ledger:
            return {"status": "duplicate_skipped", "idempotency_key": key, "record": ledger[key]}
        ledger[key] = {"customer_id": customer_id, "payment_id": payment_id, "simulated": True}
        return {"status": "executed_once", "idempotency_key": key, "record": ledger[key]}

    first = simulated_refund_op("cust_001", "pay_004")
    retry = simulated_refund_op("cust_001", "pay_004")
    return {"first_attempt": first, "retried_attempt": retry, "total_ledger_entries": len(ledger)}
