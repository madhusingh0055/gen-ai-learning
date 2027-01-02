"""Structured JSON logger (never logs credentials or sensitive customer payloads)."""

from __future__ import annotations

import json
import logging
import sys
import time
from typing import Any

from security.data_protection import redact_dict

_logger = logging.getLogger("clouddesk_ops")
if not _logger.handlers:
    _h = logging.StreamHandler(sys.stderr)
    _h.setFormatter(logging.Formatter("%(message)s"))
    _logger.addHandler(_h)
    _logger.setLevel(logging.INFO)


def emit_json_log(
    *,
    service: str,
    environment: str,
    level: str = "INFO",
    request_id: str = "",
    trace_id: str = "",
    agent_id: str = "",
    error_category: str | None = None,
    latency_ms: float | None = None,
    message: str = "",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    record = {
        "timestamp": time.time(),
        "level": level.upper(),
        "service": service,
        "environment": environment,
        "request_id": request_id,
        "trace_id": trace_id,
        "agent_id": agent_id,
        "error_category": error_category,
        "latency_ms": round(latency_ms, 2) if latency_ms is not None else None,
        "message": message,
        "extra": redact_dict(extra or {}),
    }
    _logger.log(getattr(logging, level.upper(), logging.INFO), json.dumps(record, default=str))
    return record
