"""Structured A2A observability logging (never logs credentials or private CoT)."""

from __future__ import annotations

import json
import logging
import sys
import threading
import time
from typing import Any

_logger = logging.getLogger("clouddesk_a2a")
if not _logger.handlers:
    _h = logging.StreamHandler(sys.stderr)
    _h.setFormatter(logging.Formatter("%(asctime)s [A2A] %(message)s"))
    _logger.addHandler(_h)
    _logger.setLevel(logging.INFO)

_SENSITIVE = {"token", "authorization", "password", "secret", "api_key"}
_lock = threading.Lock()
_events: list[dict[str, Any]] = []


def log_a2a_event(
    *,
    correlation_id: str,
    task_id: str | None = None,
    context_id: str | None = None,
    source_agent: str,
    destination_agent: str,
    status: str,
    duration_ms: float = 0.0,
    error_category: str | None = None,
    mcp_tool_calls: int = 0,
    model_calls: int = 0,
    token_usage: dict[str, int] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    clean_extra = {
        k: ("[REDACTED]" if k.lower() in _SENSITIVE else v)
        for k, v in (extra or {}).items()
    }
    entry = {
        "ts": time.time(),
        "correlation_id": correlation_id,
        "task_id": task_id,
        "context_id": context_id,
        "source_agent": source_agent,
        "destination_agent": destination_agent,
        "status": status,
        "duration_ms": round(duration_ms, 2),
        "error_category": error_category,
        "mcp_tool_calls": mcp_tool_calls,
        "model_calls": model_calls,
        "token_usage": token_usage,
        "extra": clean_extra,
    }
    with _lock:
        _events.append(entry)
        if len(_events) > 500:
            del _events[:-500]
    _logger.info(json.dumps(entry, default=str))
    return entry


def get_a2a_events(correlation_id: str | None = None) -> list[dict[str, Any]]:
    with _lock:
        if correlation_id is None:
            return list(_events)
        return [e for e in _events if e["correlation_id"] == correlation_id]
