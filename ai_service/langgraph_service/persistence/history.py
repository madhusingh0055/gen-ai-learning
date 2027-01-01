"""Historical checkpoint inspection wrapping `graph.get_state_history(config)`.

Key concepts for learning:
- Checkpoints are created at graph execution boundaries (supersteps), NOT after
  every arbitrary line of Python code.
- `get_state_history()` yields newest checkpoint first, each linked to its
  `parent_checkpoint_id` forming a traceable lineage (and branches on time travel!).
"""

from __future__ import annotations

from typing import Any

from langgraph_service.persistence.persistent_graph import get_app_persistent_graph
from langgraph_service.persistence.thread_manager import validate_thread_id


def get_checkpoint_history(
    thread_id: str,
    *,
    limit: int = 20,
    graph: Any = None,
) -> dict[str, Any]:
    """Return summarized checkpoint lineage for `thread_id` (newest first)."""
    tid = validate_thread_id(thread_id)
    target = graph or get_app_persistent_graph()
    config = {"configurable": {"thread_id": tid}}
    snapshots = list(target.get_state_history(config, limit=max(1, min(limit, 100))))

    items: list[dict[str, Any]] = []
    for snap in snapshots:
        cfg = snap.config.get("configurable", {}) if snap.config else {}
        pcfg = (snap.parent_config or {}).get("configurable", {})
        vals = dict(snap.values or {})
        meta = dict(snap.metadata or {})
        items.append(
            {
                "checkpoint_id": cfg.get("checkpoint_id"),
                "parent_checkpoint_id": pcfg.get("checkpoint_id"),
                "created_at": snap.created_at,
                "step": meta.get("step"),
                "source": meta.get("source"),
                "next_nodes": list(snap.next or ()),
                "summary": {
                    "intent": vals.get("intent"),
                    "customer_id": vals.get("customer_id"),
                    "active_issue": vals.get("active_issue"),
                    "message_count": len(vals.get("messages", [])),
                    "has_response": bool(vals.get("response")),
                },
            }
        )

    return {
        "thread_id": tid,
        "checkpoint_count": len(items),
        "checkpoints": items,
        "note": "Checkpoints are recorded at superstep boundaries, newest first.",
    }
