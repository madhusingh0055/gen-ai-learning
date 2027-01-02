"""Customer/thread/agent-namespaced memory helpers preventing cross-customer leaks."""

from __future__ import annotations

from typing import Any

from langgraph_service.persistence.memory_store import get_memory_store


def scoped_namespace(
    *,
    customer_id: str,
    agent_id: str,
    scope: str = "facts",
) -> tuple[str, str, str, str]:
    cid = customer_id.strip()
    aid = agent_id.strip()
    if not cid or not aid:
        raise ValueError("Both customer_id and agent_id are required for scoped memory.")
    return ("multi_agent", cid, aid, scope.strip() or "facts")


def put_agent_memory(
    *,
    customer_id: str,
    agent_id: str,
    key: str,
    value: dict[str, Any],
    scope: str = "facts",
    verified: bool = False,
    store: Any = None,
) -> dict[str, Any]:
    """Store agent-scoped memory without promoting unverified guesses as facts."""
    ns = scoped_namespace(customer_id=customer_id, agent_id=agent_id, scope=scope)
    target = store or get_memory_store()
    entry = {"value": value, "verified": bool(verified), "untrusted_data": not verified}
    target.put(ns, key.strip(), entry)
    return {"namespace": list(ns), "key": key.strip(), **entry}


def get_agent_memory(
    *,
    requesting_customer_id: str,
    target_customer_id: str,
    agent_id: str,
    key: str,
    scope: str = "facts",
    store: Any = None,
) -> dict[str, Any] | None:
    """Enforce strict customer boundary — block cross-customer memory reads!"""
    if requesting_customer_id.strip() != target_customer_id.strip():
        raise PermissionError("Cross-customer memory access is forbidden.")
    ns = scoped_namespace(customer_id=target_customer_id, agent_id=agent_id, scope=scope)
    target = store or get_memory_store()
    item = target.get(ns, key.strip())
    return item.value if item else None
