"""High-level HITL service facade powering FastAPI endpoints + LangChain middleware demo."""

from __future__ import annotations

import uuid
from typing import Any

from langgraph.types import Command

from langgraph_service.human_in_loop.approval_graph import build_approval_graph
from langgraph_service.human_in_loop.approval_manager import get_approval
from langgraph_service.persistence.checkpointer import get_sqlite_checkpointer
from langgraph_service.persistence.thread_manager import acquire_thread_lock, validate_thread_id

_cached_graph: Any = None
_cached_cp_id: int | None = None


def get_app_hitl_graph():
    global _cached_graph, _cached_cp_id
    cp = get_sqlite_checkpointer()
    if _cached_graph is None or _cached_cp_id != id(cp):
        _cached_graph = build_approval_graph(checkpointer=cp)
        _cached_cp_id = id(cp)
    return _cached_graph


def reset_cached_hitl_graph() -> None:
    global _cached_graph, _cached_cp_id
    _cached_graph = None
    _cached_cp_id = None


def _format_graph_outcome(thread_id: str, result: dict[str, Any]) -> dict[str, Any]:
    interrupts = result.get("__interrupt__") or []
    if interrupts:
        return {
            "thread_id": thread_id,
            "status": "interrupted",
            "interrupt": interrupts[0].value,
            "execution_trace": result.get("execution_trace", []),
        }
    return {
        "thread_id": thread_id,
        "status": result.get("status", "completed"),
        "response": result.get("final_response", ""),
        "proposed_action": result.get("proposed_action"),
        "execution_result": result.get("execution_result"),
        "escalation": result.get("escalation"),
        "execution_trace": result.get("execution_trace", []),
    }


def start_hitl_chat(
    message: str,
    *,
    thread_id: str | None = None,
    customer_id: str | None = None,
    payment_id: str | None = None,
    requested_tool: str | None = None,
    requested_args: dict[str, Any] | None = None,
    graph: Any = None,
) -> dict[str, Any]:
    tid = validate_thread_id(thread_id) if thread_id else f"hitl-{uuid.uuid4().hex[:10]}"
    with acquire_thread_lock(tid):
        target = graph or get_app_hitl_graph()
        out = target.invoke(
            {
                "thread_id": tid,
                "message": message.strip(),
                "customer_id": customer_id,
                "payment_id": payment_id,
                "requested_tool": requested_tool,
                "requested_args": requested_args,
                "execution_trace": [],
            },
            config={"configurable": {"thread_id": tid}},
        )
    return _format_graph_outcome(tid, out)


def submit_approval_decision(
    action_id: str,
    decision: str,
    *,
    reviewer_id: str = "local-reviewer",
    comment: str | None = None,
    edited_arguments: dict[str, Any] | None = None,
    proposal_version: int | None = None,
    graph: Any = None,
) -> dict[str, Any]:
    rec = get_approval(action_id)
    if rec is None:
        raise ValueError(f"Approval '{action_id}' not found.")
    tid = rec["thread_id"]
    with acquire_thread_lock(tid):
        target = graph or get_app_hitl_graph()
        payload: dict[str, Any] = {
            "decision": decision,
            "reviewer_id": reviewer_id,
            "comment": comment,
            "proposal_version": proposal_version if proposal_version is not None else rec["proposal_version"],
        }
        if edited_arguments is not None:
            payload["edited_arguments"] = edited_arguments
        out = target.invoke(
            Command(resume=payload),
            config={"configurable": {"thread_id": tid}},
        )
    return _format_graph_outcome(tid, out)


def resume_clarification(
    thread_id: str,
    values: dict[str, Any],
    *,
    graph: Any = None,
) -> dict[str, Any]:
    tid = validate_thread_id(thread_id)
    with acquire_thread_lock(tid):
        target = graph or get_app_hitl_graph()
        out = target.invoke(
            Command(resume=values),
            config={"configurable": {"thread_id": tid}},
        )
    return _format_graph_outcome(tid, out)


def get_hitl_mermaid() -> str:
    return get_app_hitl_graph().get_graph().draw_mermaid()


def describe_langchain_hitl_middleware() -> dict[str, Any]:
    """Inspect supported LangChain `HumanInTheLoopMiddleware` API for comparison."""
    from langchain.agents.middleware import HumanInTheLoopMiddleware

    mw = HumanInTheLoopMiddleware(
        interrupt_on={
            "create_refund": {"allowed_decisions": ["approve", "edit", "reject"]},
            "create_support_ticket": True,
        }
    )
    return {
        "middleware_class": type(mw).__name__,
        "configured_tools": ["create_refund", "create_support_ticket"],
        "comparison_note": (
            "HumanInTheLoopMiddleware provides built-in tool approval policies for "
            "standard create_agent() loops, whereas custom LangGraph interrupt() gives "
            "fine-grained multi-step clarification, version/hash binding, and escalation queues."
        ),
    }
