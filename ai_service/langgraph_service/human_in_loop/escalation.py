"""Local JSON-backed human escalation queue."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from langgraph_service.human_in_loop.audit import record_audit_event
from langgraph_service.persistence.checkpointer import DATA_DIR

ESCALATIONS_PATH = DATA_DIR / "escalations.json"
_esc_lock = threading.RLock()


def _load(path: Path | None = None) -> list[dict[str, Any]]:
    target = path or ESCALATIONS_PATH
    if not target.exists():
        return []
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def _save(items: list[dict[str, Any]], path: Path | None = None) -> None:
    target = path or ESCALATIONS_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(items, indent=2), encoding="utf-8")
    os.replace(tmp, target)


def create_escalation(
    *,
    thread_id: str,
    customer_id: str | None,
    issue_summary: str,
    reason: str,
    evidence_refs: list[str] | None = None,
    priority: str = "high",
    action_id: str | None = None,
    reviewer_id: str = "system",
    path: Path | None = None,
    audit_path: Path | None = None,
) -> dict[str, Any]:
    record = {
        "escalation_id": f"ESC-{uuid.uuid4().hex[:8].upper()}",
        "thread_id": thread_id,
        "customer_id": customer_id,
        "issue_summary": issue_summary,
        "reason": reason,
        "evidence_refs": evidence_refs or [],
        "priority": priority,
        "status": "pending_human_review",
        "human_reviewed": False,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with _esc_lock:
        items = _load(path)
        items.append(record)
        _save(items, path)
    record_audit_event(
        thread_id=thread_id,
        action_id=action_id,
        proposal_version=None,
        event_type="escalation_created",
        result_status="pending_human_review",
        reviewer_id=reviewer_id,
        details={"escalation_id": record["escalation_id"], "reason": reason},
        log_path=audit_path,
    )
    return record


def list_escalations(*, status: str | None = None, path: Path | None = None) -> list[dict[str, Any]]:
    with _esc_lock:
        items = _load(path)
        if status is None:
            return items
        return [i for i in items if i.get("status") == status]
