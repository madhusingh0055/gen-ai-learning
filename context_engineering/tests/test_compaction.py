"""Tests for context compaction & SQLite offloading authorization/restart."""

from __future__ import annotations

from pathlib import Path

import pytest

from context_engineering.compaction import compact_agent_context
from context_engineering.context_offloading import ContextOffloadStore, OffloadAccessError


def test_compaction_offloads_large_outputs_and_preserves_state(tmp_path: Path) -> None:
    db = tmp_path / "offload.sqlite"
    store = ContextOffloadStore(db_path=db)
    big_tool = "payment_record " * 200
    messages = [
        {"role": "user", "content": "Check cust_001 payments."},
        {"role": "tool", "name": "get_payment_history", "tool_call_id": "t1", "content": big_tool},
        {"role": "assistant", "content": "Duplicate found, pending approval."},
        {"role": "user", "content": "What next?"},
    ]
    state = {"checkpoint_id": "chk-9", "approval_status": "pending_approval", "idempotency_key": "idem-1"}
    res = compact_agent_context(
        messages,
        customer_id="cust_001",
        max_tokens=100,
        preserve_recent_messages=2,
        task_state=state,
        offload_store=store,
        large_output_threshold_tokens=50,
    )
    assert res["compacted"] is True
    assert res["tokens_after"] < res["tokens_before"]
    assert res["preserved_state"] == state
    assert len(res["offload_refs"]) == 1

    # Simulated restart recovery + customer authorization enforcement
    reopened = ContextOffloadStore(db_path=db)
    ref_id = res["offload_refs"][0]["ref_id"]
    assert reopened.retrieve(ref_id, customer_id="cust_001", start=0, end=20).startswith("payment_record")
    with pytest.raises(OffloadAccessError):
        reopened.retrieve(ref_id, customer_id="cust_002")
