"""Persistent JSON approval store with lifecycle states & atomic locking.

Approval states:
- pending -> approved -> executing -> executed
- pending -> rejected
- pending -> superseded (when arguments are edited!)
- pending -> expired (past TTL)
- executing -> failed | reconciliation_required
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from langgraph_service.human_in_loop.action_policy import classify_action_risk
from langgraph_service.human_in_loop.idempotency import build_idempotency_key, compute_argument_hash
from langgraph_service.persistence.checkpointer import DATA_DIR

APPROVALS_PATH = DATA_DIR / "approvals.json"
DEFAULT_TTL_SECONDS = 3600
_approvals_lock = threading.RLock()


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.isoformat().replace("+00:00", "Z")


def _load_approvals(path: Path | None = None) -> dict[str, dict[str, Any]]:
    target = path or APPROVALS_PATH
    if not target.exists():
        return {}
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def _save_approvals(data: dict[str, dict[str, Any]], path: Path | None = None) -> None:
    target = path or APPROVALS_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, target)


def is_approval_expired(record: dict[str, Any], *, now: datetime | None = None) -> bool:
    exp = record.get("expires_at")
    if not exp:
        return False
    exp_dt = datetime.fromisoformat(exp.replace("Z", "+00:00"))
    return (now or _utc_now()) >= exp_dt


def create_approval_proposal(
    *,
    thread_id: str,
    tool_name: str,
    arguments: dict[str, Any],
    explanation: str,
    ttl_seconds: int = DEFAULT_TTL_SECONDS,
    action_id: str | None = None,
    proposal_version: int = 1,
    path: Path | None = None,
) -> dict[str, Any]:
    """Create and persist a new approval proposal bound to its exact argument hash."""
    policy = classify_action_risk(tool_name, arguments)
    aid = action_id or f"ACT-{uuid.uuid4().hex[:8].upper()}"
    now = _utc_now()
    arg_hash = compute_argument_hash(tool_name, arguments)
    idem_key = build_idempotency_key(aid, proposal_version)
    record: dict[str, Any] = {
        "action_id": aid,
        "proposal_version": proposal_version,
        "thread_id": thread_id,
        "tool_name": tool_name,
        "arguments": arguments,
        "argument_hash": arg_hash,
        "idempotency_key": idem_key,
        "risk_level": policy["risk_level"],
        "requires_approval": policy["requires_approval"],
        "policy_allowed": policy["allowed"],
        "explanation": explanation,
        "status": "pending",
        "reviewer_id": None,
        "decision_comment": None,
        "execution_result": None,
        "created_at": _iso(now),
        "updated_at": _iso(now),
        "expires_at": _iso(now + timedelta(seconds=ttl_seconds)),
    }
    with _approvals_lock:
        store = _load_approvals(path)
        store[aid] = record
        _save_approvals(store, path)
    return record


def get_approval(action_id: str, *, path: Path | None = None) -> dict[str, Any] | None:
    with _approvals_lock:
        store = _load_approvals(path)
        rec = store.get(action_id)
        if rec and rec["status"] == "pending" and is_approval_expired(rec):
            rec["status"] = "expired"
            rec["updated_at"] = _iso(_utc_now())
            store[action_id] = rec
            _save_approvals(store, path)
        return rec


def list_approvals(*, status: str | None = "pending", path: Path | None = None) -> list[dict[str, Any]]:
    with _approvals_lock:
        store = _load_approvals(path)
        changed = False
        out: list[dict[str, Any]] = []
        for aid, rec in store.items():
            if rec["status"] == "pending" and is_approval_expired(rec):
                rec["status"] = "expired"
                rec["updated_at"] = _iso(_utc_now())
                store[aid] = rec
                changed = True
            if status is None or rec.get("status") == status:
                out.append(rec)
        if changed:
            _save_approvals(store, path)
        return sorted(out, key=lambda r: r.get("updated_at", ""), reverse=True)


def transition_approval_status(
    action_id: str,
    new_status: str,
    *,
    expected_statuses: set[str] | None = None,
    reviewer_id: str | None = None,
    comment: str | None = None,
    execution_result: dict[str, Any] | None = None,
    expected_version: int | None = None,
    path: Path | None = None,
) -> dict[str, Any]:
    """Atomically transition an approval record after verifying current state/version/TTL."""
    with _approvals_lock:
        store = _load_approvals(path)
        rec = store.get(action_id)
        if rec is None:
            raise ValueError(f"Approval '{action_id}' not found.")
        if rec["status"] == "pending" and is_approval_expired(rec):
            rec["status"] = "expired"
            rec["updated_at"] = _iso(_utc_now())
            store[action_id] = rec
            _save_approvals(store, path)
            raise ValueError(f"Approval '{action_id}' has expired.")
        if expected_version is not None and rec["proposal_version"] != expected_version:
            raise ValueError(
                f"Proposal version mismatch for '{action_id}': expected v{expected_version}, current is v{rec['proposal_version']}."
            )
        if expected_statuses is not None and rec["status"] not in expected_statuses:
            raise ValueError(
                f"Cannot transition '{action_id}' from '{rec['status']}' to '{new_status}'."
            )
        rec["status"] = new_status
        rec["updated_at"] = _iso(_utc_now())
        if reviewer_id is not None:
            rec["reviewer_id"] = reviewer_id
        if comment is not None:
            rec["decision_comment"] = comment
        if execution_result is not None:
            rec["execution_result"] = execution_result
        store[action_id] = rec
        _save_approvals(store, path)
        return rec


def supersede_with_edit(
    action_id: str,
    *,
    new_arguments: dict[str, Any],
    reviewer_id: str,
    comment: str | None = None,
    path: Path | None = None,
) -> dict[str, Any]:
    """Mark old approval version superseded and return a fresh pending version bound to new hash."""
    with _approvals_lock:
        store = _load_approvals(path)
        old = store.get(action_id)
        if old is None:
            raise ValueError(f"Approval '{action_id}' not found.")
        if old["status"] not in ("pending", "approved"):
            raise ValueError(f"Cannot edit approval '{action_id}' in status '{old['status']}'.")
        # Invalidate old approval by incrementing version & archiving history.
        old_history = list(old.get("superseded_versions") or [])
        old_history.append(
            {
                "proposal_version": old["proposal_version"],
                "arguments": old["arguments"],
                "argument_hash": old["argument_hash"],
                "status": "superseded",
                "superseded_by": reviewer_id,
                "superseded_at": _iso(_utc_now()),
            }
        )
        new_version = int(old["proposal_version"]) + 1
        policy = classify_action_risk(old["tool_name"], new_arguments)
        now = _utc_now()
        updated = {
            **old,
            "proposal_version": new_version,
            "arguments": new_arguments,
            "argument_hash": compute_argument_hash(old["tool_name"], new_arguments),
            "idempotency_key": build_idempotency_key(action_id, new_version),
            "risk_level": policy["risk_level"],
            "requires_approval": policy["requires_approval"],
            "status": "pending",  # Changing arguments ALWAYS invalidates prior approval!
            "reviewer_id": None,
            "decision_comment": comment,
            "superseded_versions": old_history,
            "updated_at": _iso(now),
            "expires_at": _iso(now + timedelta(seconds=DEFAULT_TTL_SECONDS)),
        }
        store[action_id] = updated
        _save_approvals(store, path)
        return updated
