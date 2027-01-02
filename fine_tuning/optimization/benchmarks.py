"""Model inference latency & memory benchmark helper."""

from __future__ import annotations

import time
from typing import Callable


def benchmark_predictor(predict_fn: Callable[[str], object], samples: list[str]) -> dict:
    t0 = time.perf_counter()
    for s in samples:
        predict_fn(s)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    avg = elapsed_ms / max(len(samples), 1)
    return {"samples": len(samples), "total_ms": round(elapsed_ms, 2), "avg_ms": round(avg, 3)}
