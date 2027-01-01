"""LangGraph interrupt() fundamentals, restart behavior, breakpoints & multi-interrupts.

Key concepts for learning:
- Dynamic `interrupt(payload)`:
  - Raises an internal pause signal that saves state to the checkpointer and
    returns `payload` to the caller under `__interrupt__`.
  - When resumed with `Command(resume=value)`, the ENTIRE interrupted node
    restarts from line 1, and `interrupt(...)` returns `value`.
  - Therefore, NEVER place external writes BEFORE `interrupt()`!
- Static breakpoints (`interrupt_before` / `interrupt_after`):
  - Debugging hooks configured at `compile()` time, distinct from dynamic
    business-approval `interrupt()` calls.
- Never swallow `interrupt()` inside a broad `except Exception:` block!
"""

from __future__ import annotations

from typing import Any, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


class BasicApprovalState(TypedDict):
    request: str
    approved: bool


def demo_basic_interrupt() -> dict[str, Any]:
    """Minimal non-LLM interrupt() -> Command(resume=...) example."""

    def approval_node(state: BasicApprovalState) -> dict[str, bool]:
        decision = interrupt({
            "question": "Do you approve this request?",
            "request": state["request"],
        })
        return {"approved": bool(decision["approved"])}

    builder = StateGraph(BasicApprovalState)
    builder.add_node("approval", approval_node)
    builder.add_edge(START, "approval")
    builder.add_edge("approval", END)
    graph = builder.compile(checkpointer=InMemorySaver())

    cfg = {"configurable": {"thread_id": "approval-demo-001"}}
    paused = graph.invoke({"request": "Create support ticket", "approved": False}, config=cfg)
    resumed = graph.invoke(Command(resume={"approved": True}), config=cfg)
    return {
        "paused_has_interrupt": "__interrupt__" in paused,
        "resumed": resumed,
    }


def demo_node_restart_behavior() -> dict[str, Any]:
    """Prove code BEFORE interrupt() executes again when the node resumes."""
    counts = {"before_interrupt": 0, "after_interrupt": 0}

    class _S(TypedDict):
        approved: bool

    def node(state: _S) -> dict[str, bool]:
        counts["before_interrupt"] += 1
        decision = interrupt({"question": "Proceed?"})
        counts["after_interrupt"] += 1
        return {"approved": bool(decision.get("approved"))}

    b = StateGraph(_S)
    b.add_node("approval", node)
    b.add_edge(START, "approval")
    b.add_edge("approval", END)
    g = b.compile(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "restart-demo"}}

    g.invoke({"approved": False}, config=cfg)
    g.invoke(Command(resume={"approved": True}), config=cfg)
    return counts  # Expected: before_interrupt=2, after_interrupt=1


def demo_static_breakpoint() -> dict[str, Any]:
    """Debug breakpoint using compile(interrupt_before=['step_two'])."""

    class _S(TypedDict):
        log: list[str]

    b = StateGraph(_S)
    b.add_node("step_one", lambda s: {"log": s["log"] + ["one"]})
    b.add_node("step_two", lambda s: {"log": s["log"] + ["two"]})
    b.add_edge(START, "step_one")
    b.add_edge("step_one", "step_two")
    b.add_edge("step_two", END)
    g = b.compile(checkpointer=InMemorySaver(), interrupt_before=["step_two"])
    cfg = {"configurable": {"thread_id": "bp-demo"}}

    paused = g.invoke({"log": []}, config=cfg)
    snap = g.get_state(cfg)
    resumed = g.invoke(None, config=cfg)
    return {"paused_log": paused["log"], "next_nodes": list(snap.next), "resumed_log": resumed["log"]}


def demo_sequential_multi_interrupt() -> dict[str, Any]:
    """Two sequential interrupts: (1) collect missing payment_id, (2) approve refund."""

    class _MS(TypedDict, total=False):
        payment_id: str
        approved: bool

    def collect_payment(state: _MS) -> dict[str, Any]:
        info = interrupt({
            "type": "clarification",
            "question": "Which payment_id should be refunded?",
            "required_fields": ["payment_id"],
        })
        return {"payment_id": str(info["payment_id"])}

    def approve_refund(state: _MS) -> dict[str, Any]:
        dec = interrupt({
            "type": "action_approval",
            "payment_id": state["payment_id"],
            "allowed_decisions": ["approve", "reject"],
        })
        return {"approved": dec.get("decision") == "approve"}

    b = StateGraph(_MS)
    b.add_node("collect_payment", collect_payment)
    b.add_node("approve_refund", approve_refund)
    b.add_edge(START, "collect_payment")
    b.add_edge("collect_payment", "approve_refund")
    b.add_edge("approve_refund", END)
    g = b.compile(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "multi-int-demo"}}

    s1 = g.invoke({}, config=cfg)
    s2 = g.invoke(Command(resume={"payment_id": "pay_004"}), config=cfg)
    s3 = g.invoke(Command(resume={"decision": "approve"}), config=cfg)
    return {
        "pause_1_type": s1["__interrupt__"][0].value["type"],
        "pause_2_type": s2["__interrupt__"][0].value["type"],
        "final": s3,
    }
