"""Latency percentile calculations (p50, p95, p99)."""

from __future__ import annotations

import math


def latency_summary(samples_ms: list[float]) -> dict[str, float]:
    if not samples_ms:
        return {"count": 0, "avg_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    s = sorted(samples_ms)
    def _pct(p: float) -> float:
        idx = min(len(s) - 1, max(0, math.ceil(p * len(s)) - 1))
        return round(s[idx], 2)
    return {
        "count": len(s),
        "avg_ms": round(sum(s) / len(s), 2),
        "p50_ms": _pct(0.50),
        "p95_ms": _pct(0.95),
        "max_ms": round(s[-1], 2),
    }
