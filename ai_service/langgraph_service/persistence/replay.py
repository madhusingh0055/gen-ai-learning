"""Read-only checkpoint replay from an earlier execution boundary.

Key concepts for learning:
- Replay (`graph.invoke(None, config=selected_checkpoint.config)`):
  - Loads the exact state snapshot saved at `selected_checkpoint` and re-runs
    only downstream nodes.
  - Replay does NOT guarantee identical LLM outputs on non-deterministic models
    and WILL consume additional API calls for every re-executed LLM node.
"""

from __future__ import annotations

import time
from typing import Any

from langgraph_service.persistence.persistent_graph import get_app_persistent_graph
from langgraph_service.persistence.thread_manager import acquire_thread_lock, validate_thread_id


def replay_from_checkpoint(
    thread_id: str,
    checkpoint_id: str,
    *,
    graph: Any = None,
) -> dict[str, Any]:
    """Replay downstream execution starting from a chosen historical checkpoint."""
    tid = validate_thread_id(thread_id)
    target_cp = checkpoint_id.strip()
    if not target_cp:
        raise ValueError("checkpoint_id cannot be empty.")

    t0 = time.perf_counter()
    with acquire_thread_lock(tid):
        target = graph or get_app_persistent_graph()
        base_cfg = {"configurable": {"thread_id": tid}}
        selected = None
        for snap in target.get_state_history(base_cfg):
            if snap.config.get("configurable", {}).get("checkpoint_id") == target_cp:
                selected = snap
                break
        if selected is None:
            raise ValueError(f"Checkpoint '{target_cp}' not found for thread '{tid}'.")

        before_next = list(selected.next or ())
        out = target.invoke(None, config=selected.config)
        new_snap = target.get_state(base_cfg)
        new_cp = new_snap.config.get("configurable", {}).get("checkpoint_id")

    return {
        "thread_id": tid,
        "replayed_from_checkpoint_id": target_cp,
        "replayed_next_nodes": before_next,
        "new_checkpoint_id": new_cp,
        "response": out.get("response"),
        "intent": out.get("intent"),
        "execution_time_ms": round((time.perf_counter() - t0) * 1000, 2),
        "note": "Replay is read-only here; LLM outputs may vary across replays.",
    }
