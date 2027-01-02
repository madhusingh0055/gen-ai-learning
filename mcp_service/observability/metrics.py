"""Thread-safe in-memory metrics collector for MCP gateway calls."""

from __future__ import annotations

import threading
from typing import Any


class MetricsRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[tuple[str, str, str], int] = {}
        self._durations: dict[tuple[str, str], list[float]] = {}

    def record(self, server: str, tool: str, status: str, duration_ms: float) -> None:
        with self._lock:
            key = (server, tool, status)
            self._counters[key] = self._counters.get(key, 0) + 1
            dkey = (server, tool)
            bucket = self._durations.setdefault(dkey, [])
            bucket.append(duration_ms)
            if len(bucket) > 500:
                del bucket[:-500]

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            counts = [
                {"server": s, "tool": t, "status": st, "count": c}
                for (s, t, st), c in sorted(self._counters.items())
            ]
            latencies = [
                {
                    "server": s,
                    "tool": t,
                    "samples": len(vals),
                    "avg_ms": round(sum(vals) / len(vals), 2),
                    "max_ms": round(max(vals), 2),
                }
                for (s, t), vals in sorted(self._durations.items())
                if vals
            ]
            return {"counts": counts, "latencies": latencies}

    def clear(self) -> None:
        with self._lock:
            self._counters.clear()
            self._durations.clear()


DEFAULT_METRICS = MetricsRegistry()
