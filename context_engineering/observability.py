"""Lightweight metrics and telemetry for Context Engineering operations."""

from __future__ import annotations

import threading
import time
from typing import Any


class ContextMetrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: list[dict[str, Any]] = []

    def record(
        self,
        operation: str,
        *,
        tokens_before: int = 0,
        tokens_after: int = 0,
        dropped_items: int = 0,
        compression_attempts: int = 0,
        duration_ms: float = 0.0,
    ) -> None:
        with self._lock:
            self._events.append(
                {
                    "ts": time.time(),
                    "operation": operation,
                    "tokens_before": tokens_before,
                    "tokens_after": tokens_after,
                    "tokens_saved": max(0, tokens_before - tokens_after),
                    "dropped_items": dropped_items,
                    "compression_attempts": compression_attempts,
                    "duration_ms": round(duration_ms, 2),
                }
            )
            if len(self._events) > 500:
                del self._events[:-500]

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            total = len(self._events)
            saved = sum(e["tokens_saved"] for e in self._events)
            return {
                "operation_count": total,
                "total_tokens_saved": saved,
                "recent_events": list(self._events[-20:]),
            }

    def clear(self) -> None:
        with self._lock:
            self._events.clear()


DEFAULT_CONTEXT_METRICS = ContextMetrics()
