"""Console-based OpenTelemetry-compatible tracing store (zero extra infra)."""

from __future__ import annotations

import logging
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from typing import Any, Iterator

from pydantic import BaseModel, Field

_SENSITIVE_KEYS = {"token", "access_token", "authorization", "password", "secret", "api_key"}

_logger = logging.getLogger("clouddesk_mcp.trace")
if not _logger.handlers:
    _handler = logging.StreamHandler(sys.stderr)
    _handler.setFormatter(logging.Formatter("%(asctime)s [TRACE] %(message)s"))
    _logger.addHandler(_handler)
    _logger.setLevel(logging.INFO)


def _redact(data: dict[str, Any]) -> dict[str, Any]:
    clean: dict[str, Any] = {}
    for k, v in data.items():
        if k.lower() in _SENSITIVE_KEYS:
            clean[k] = "[REDACTED]"
        elif isinstance(v, dict):
            clean[k] = _redact(v)
        else:
            clean[k] = v
    return clean


class TraceSpan(BaseModel):
    span_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    request_id: str
    correlation_id: str
    server: str
    tool: str
    agent_name: str | None = None
    status: str = "running"
    error_category: str | None = None
    duration_ms: float = 0.0
    model_calls: int = 0
    token_usage: dict[str, int] | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)
    started_at: float = Field(default_factory=time.time)
    ended_at: float | None = None


class TraceStore:
    """Thread-safe in-memory trace repository queryable by request_id."""

    def __init__(self, max_requests: int = 500) -> None:
        self._lock = threading.Lock()
        self._spans: dict[str, list[TraceSpan]] = {}
        self._max_requests = max_requests

    def record(self, span: TraceSpan) -> None:
        with self._lock:
            if span.request_id not in self._spans and len(self._spans) >= self._max_requests:
                oldest = next(iter(self._spans))
                self._spans.pop(oldest, None)
            self._spans.setdefault(span.request_id, []).append(span)
        _logger.info(
            "req=%s corr=%s server=%s tool=%s status=%s duration_ms=%.2f err=%s",
            span.request_id,
            span.correlation_id,
            span.server,
            span.tool,
            span.status,
            span.duration_ms,
            span.error_category,
        )

    def get(self, request_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return [s.model_dump() for s in self._spans.get(request_id, [])]

    def clear(self) -> None:
        with self._lock:
            self._spans.clear()


DEFAULT_TRACE_STORE = TraceStore()


@contextmanager
def start_span(
    *,
    request_id: str,
    correlation_id: str,
    server: str,
    tool: str,
    agent_name: str | None = None,
    attributes: dict[str, Any] | None = None,
    store: TraceStore = DEFAULT_TRACE_STORE,
) -> Iterator[TraceSpan]:
    span = TraceSpan(
        request_id=request_id,
        correlation_id=correlation_id,
        server=server,
        tool=tool,
        agent_name=agent_name,
        attributes=_redact(attributes or {}),
    )
    t0 = time.perf_counter()
    try:
        yield span
        if span.status == "running":
            span.status = "ok"
    except Exception as exc:
        span.status = "error"
        span.error_category = span.error_category or type(exc).__name__
        raise
    finally:
        span.duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        span.ended_at = time.time()
        span.attributes = _redact(span.attributes)
        store.record(span)
