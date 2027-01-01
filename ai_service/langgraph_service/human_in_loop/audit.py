"""Append-oriented local JSON audit log for HITL actions and decisions.

Security note:
- A local JSON file is NOT tamper-proof and is intended only for local learning.
- Never log API keys, credentials, or unnecessary personal data.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from langgraph_service.persistence.checkpointer import DATA_DIR

AUDIT_LOG_PATH = DATA_DIR / "audit_log.json"
_audit_lock = threading.RLock()


def _load_events(path: Path | None = None) -> list[dict[str, Any]]:
    target = path or AUDIT_LOG_PATH
    if not target.exists():
        return []
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def _save_events(events: list[dict[str, Any]], path: Path | None = None) -> None:
    target = path or AUDIT_LOG_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(events, indent=2), encoding="utf-8")
    os.replace(tmp, target)


def record_audit_event(
    *,
    thread_id: str,
    action_id: str | None,
    proposal_version: int | None,
    event_type: str,
    result_status: str,
    reviewer_id: str = "system",
    details: dict[str, Any] | None = None,
    log_path: Path | None = None,
) -> dict[str, Any]:
    event = {
        "event_id": f"EVT-{uuid.uuid4().hex[:10].upper()}",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "thread_id": thread_id,
        "action_id": action_id,
        "proposal_version": proposal_version,
        "event_type": event_type,
        "reviewer_id": reviewer_id,
        "result_status": result_status,
        "details": details or {},
    }
    with _audit_lock:
        events = _load_events(log_path)
        events.append(event)
        _save_events(events, log_path)
    return event


def get_audit_events(thread_id: str, *, log_path: Path | None = None) -> list[dict[str, Any]]:
    with _audit_lock:
        return [e for e in _load_events(log_path) if e.get("thread_id") == thread_id]
