"""Sanitized StateSnapshot inspection and allowlisted state modification."""

from __future__ import annotations

from typing import Any

from langgraph_service.persistence.persistent_graph import get_app_persistent_graph
from langgraph_service.persistence.thread_manager import acquire_thread_lock, validate_thread_id

ALLOWLISTED_STATE_FIELDS = frozenset({"customer_id", "intent", "active_issue"})
ALLOWED_INTENTS = frozenset({"account", "billing", "refund", "subscription", "technical", "general", "unknown"})


def _serialize_message(msg: Any) -> dict[str, Any]:
    return {
        "id": getattr(msg, "id", None),
        "type": getattr(msg, "type", type(msg).__name__),
        "content": str(getattr(msg, "content", msg))[:500],
    }


def sanitize_snapshot(snapshot: Any) -> dict[str, Any]:
    """Convert a LangGraph `StateSnapshot` into a clean, safe API payload."""
    values = dict(snapshot.values or {})
    messages = [_serialize_message(m) for m in values.get("messages", [])]
    cp_cfg = snapshot.config.get("configurable", {}) if getattr(snapshot, "config", None) else {}
    parent_cfg = (
        snapshot.parent_config.get("configurable", {})
        if getattr(snapshot, "parent_config", None)
        else {}
    )
    tasks = [
        {"name": getattr(t, "name", str(t)), "id": getattr(t, "id", None)}
        for t in (getattr(snapshot, "tasks", None) or ())
    ]
    return {
        "thread_id": cp_cfg.get("thread_id"),
        "checkpoint_id": cp_cfg.get("checkpoint_id"),
        "parent_checkpoint_id": parent_cfg.get("checkpoint_id"),
        "created_at": getattr(snapshot, "created_at", None),
        "next_nodes": list(getattr(snapshot, "next", ()) or ()),
        "metadata": dict(getattr(snapshot, "metadata", None) or {}),
        "pending_tasks": tasks,
        "values": {
            "customer_id": values.get("customer_id"),
            "intent": values.get("intent"),
            "active_issue": values.get("active_issue"),
            "response": values.get("response"),
            "iteration": values.get("iteration"),
            "retrieved_documents": values.get("retrieved_documents", []),
            "message_count": len(messages),
            "messages": messages,
        },
    }


def get_thread_state(thread_id: str, *, graph: Any = None) -> dict[str, Any]:
    tid = validate_thread_id(thread_id)
    target = graph or get_app_persistent_graph()
    snap = target.get_state({"configurable": {"thread_id": tid}})
    return sanitize_snapshot(snap)


def update_thread_state(
    thread_id: str,
    updates: dict[str, Any],
    *,
    as_node: str | None = None,
    graph: Any = None,
) -> dict[str, Any]:
    """Apply strictly allowlisted state updates and return the new StateSnapshot."""
    tid = validate_thread_id(thread_id)
    invalid = set(updates.keys()) - ALLOWLISTED_STATE_FIELDS
    if invalid:
        raise ValueError(
            f"Disallowed state fields: {sorted(invalid)}. Allowed: {sorted(ALLOWLISTED_STATE_FIELDS)}."
        )
    if "intent" in updates and updates["intent"] is not None:
        if str(updates["intent"]).lower() not in ALLOWED_INTENTS:
            raise ValueError(f"Unsupported intent '{updates['intent']}'. Allowed: {sorted(ALLOWED_INTENTS)}.")

    with acquire_thread_lock(tid):
        target = graph or get_app_persistent_graph()
        config = {"configurable": {"thread_id": tid}}
        target.update_state(config, updates, as_node=as_node)
        snap = target.get_state(config)
    return {
        "updated_fields": sorted(updates.keys()),
        "as_node": as_node,
        "snapshot": sanitize_snapshot(snap),
    }
