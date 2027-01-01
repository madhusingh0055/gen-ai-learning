"""Time travel and state branching workflow.

Key concepts for learning:
- Branching preserves history:
  - Calling `update_state(historical_checkpoint.config, {...}, as_node="classify")`
    creates a NEW forked checkpoint without erasing the original branch!
  - Continuing from the forked checkpoint runs downstream nodes under the
    corrected state so you can compare original vs. modified branches side by side.
"""

from __future__ import annotations

import time
from typing import Any

from langgraph_service.persistence.persistent_graph import get_app_persistent_graph
from langgraph_service.persistence.state_manager import ALLOWED_INTENTS
from langgraph_service.persistence.thread_manager import acquire_thread_lock, validate_thread_id


def branch_from_checkpoint(
    thread_id: str,
    *,
    new_intent: str = "refund",
    checkpoint_id: str | None = None,
    as_node: str = "classify",
    graph: Any = None,
) -> dict[str, Any]:
    """Fork a historical checkpoint with a corrected intent and compare both branches."""
    tid = validate_thread_id(thread_id)
    clean_intent = new_intent.strip().lower()
    if clean_intent not in ALLOWED_INTENTS:
        raise ValueError(f"Unsupported intent '{new_intent}'. Allowed: {sorted(ALLOWED_INTENTS)}.")

    t0 = time.perf_counter()
    with acquire_thread_lock(tid):
        target = graph or get_app_persistent_graph()
        base_cfg = {"configurable": {"thread_id": tid}}
        history = list(target.get_state_history(base_cfg))
        if not history:
            raise ValueError(f"No checkpoints found for thread '{tid}'.")

        original_latest = history[0]
        fork_source = None
        if checkpoint_id:
            for snap in history:
                if snap.config.get("configurable", {}).get("checkpoint_id") == checkpoint_id.strip():
                    fork_source = snap
                    break
            if fork_source is None:
                raise ValueError(f"Checkpoint '{checkpoint_id}' not found for thread '{tid}'.")
        else:
            # Default: pick the checkpoint right after `classify` (where next == ('retrieve',))
            # so updating intent re-runs retrieve -> generate on the new branch.
            fork_source = next((s for s in history if "retrieve" in (s.next or ())), original_latest)

        fork_cfg = target.update_state(
            fork_source.config,
            {"intent": clean_intent, "active_issue": f"branched_{clean_intent}"},
            as_node=as_node,
        )
        branched_out = target.invoke(None, config=fork_cfg)
        new_latest = target.get_state(base_cfg)

    return {
        "thread_id": tid,
        "original_branch": {
            "checkpoint_id": original_latest.config.get("configurable", {}).get("checkpoint_id"),
            "intent": original_latest.values.get("intent"),
            "response": original_latest.values.get("response"),
        },
        "forked_from_checkpoint_id": fork_source.config.get("configurable", {}).get("checkpoint_id"),
        "modified_branch": {
            "fork_checkpoint_id": fork_cfg.get("configurable", {}).get("checkpoint_id"),
            "final_checkpoint_id": new_latest.config.get("configurable", {}).get("checkpoint_id"),
            "intent": branched_out.get("intent"),
            "active_issue": branched_out.get("active_issue"),
            "response": branched_out.get("response"),
        },
        "execution_time_ms": round((time.perf_counter() - t0) * 1000, 2),
        "history_preserved": True,
    }
