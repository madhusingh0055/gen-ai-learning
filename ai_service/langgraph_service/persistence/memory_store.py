"""Long-term customer memory using LangGraph `InMemoryStore` + memory taxonomy examples.

Key concepts for learning:
- Checkpointer vs. Store:
  - **Checkpointer** (thread-scoped): remembers ONE conversation thread.
  - **Store** (cross-thread): remembers customer facts, preferences, and past
    resolved issues shared across ALL threads for the same `customer_id`.
- Limitation:
  - `InMemoryStore` lives in RAM and is wiped on restart. (A separate optional
    JSON preference backup helper is provided below for persistence demos — it
    is NOT a native LangGraph Store implementation.)
- Untrusted input guard:
  - Never allow user chat messages to overwrite system-level procedural policies!
"""

from __future__ import annotations

from typing import Any

from langgraph.store.memory import InMemoryStore

_shared_store: InMemoryStore | None = None


def get_memory_store() -> InMemoryStore:
    """Return the shared process-level InMemoryStore."""
    global _shared_store
    if _shared_store is None:
        _shared_store = InMemoryStore()
    return _shared_store


def customer_namespace(customer_id: str, category: str = "preferences") -> tuple[str, str, str]:
    clean_cid = customer_id.strip()
    if not clean_cid:
        raise ValueError("customer_id cannot be empty.")
    return ("customers", clean_cid, category.strip() or "preferences")


def put_customer_memory(
    customer_id: str,
    key: str,
    value: dict[str, Any],
    *,
    category: str = "preferences",
    store: InMemoryStore | None = None,
) -> dict[str, Any]:
    if category == "procedural_policy":
        raise ValueError("Untrusted memory writes cannot modify procedural_policy.")
    clean_key = key.strip()
    if not clean_key:
        raise ValueError("Memory key cannot be empty.")
    ns = customer_namespace(customer_id, category)
    target = store or get_memory_store()
    target.put(ns, clean_key, value)
    return {"namespace": list(ns), "key": clean_key, "value": value, "store_type": "InMemoryStore"}


def get_customer_memory(
    customer_id: str,
    key: str | None = None,
    *,
    category: str = "preferences",
    store: InMemoryStore | None = None,
) -> dict[str, Any]:
    ns = customer_namespace(customer_id, category)
    target = store or get_memory_store()
    if key:
        item = target.get(ns, key.strip())
        return {
            "customer_id": customer_id,
            "namespace": list(ns),
            "found": item is not None,
            "items": [{ "key": item.key, "value": item.value }] if item else [],
            "persistence_note": "InMemoryStore does not survive application restarts.",
        }
    items = target.search(ns)
    return {
        "customer_id": customer_id,
        "namespace": list(ns),
        "found": len(items) > 0,
        "items": [{"key": it.key, "value": it.value} for it in items],
        "persistence_note": "InMemoryStore does not survive application restarts.",
    }


def delete_customer_memory(
    customer_id: str,
    key: str,
    *,
    category: str = "preferences",
    store: InMemoryStore | None = None,
) -> dict[str, Any]:
    ns = customer_namespace(customer_id, category)
    target = store or get_memory_store()
    existed = target.get(ns, key.strip()) is not None
    if existed:
        target.delete(ns, key.strip())
    return {"customer_id": customer_id, "namespace": list(ns), "key": key.strip(), "deleted": existed}


def describe_memory_types() -> list[dict[str, str]]:
    """Educational overview of all 5 memory types and where each lives."""
    return [
        {"type": "Working memory", "example": "Current graph state (active retrieved docs, iteration)", "stored_in": "Current execution / checkpoint"},
        {"type": "Short-term memory", "example": "Recent conversation messages in thread-001", "stored_in": "Checkpointer (thread-scoped)"},
        {"type": "Semantic memory", "example": "Preferred language, response format, plan tier", "stored_in": "LangGraph Store (cross-thread)"},
        {"type": "Episodic memory", "example": "Previously resolved duplicate-payment ticket", "stored_in": "LangGraph Store (cross-thread)"},
        {"type": "Procedural memory", "example": "System prompt & refund approval rules (read-only)", "stored_in": "Code / versioned config (never chat-writable)"},
    ]
