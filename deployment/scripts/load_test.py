"""Reproducible local synthetic load test (NEVER hits external NVIDIA NIM)."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient

from deployment.ops_api import DEFAULT_OPS_METRICS, create_ops_app
from evaluation.metrics.performance import latency_summary


def run_local_load_test(total_requests: int = 100, concurrency: int = 10) -> dict:
    app = create_ops_app()
    client = TestClient(app)
    latencies: list[float] = []
    errors = 0

    def _hit(_: int) -> tuple[float, bool]:
        t0 = time.perf_counter()
        resp = client.get("/health/live")
        ms = (time.perf_counter() - t0) * 1000.0
        ok = resp.status_code == 200
        DEFAULT_OPS_METRICS.record_request(ms, is_error=not ok)
        return ms, ok

    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for ms, ok in pool.map(_hit, range(total_requests)):
            latencies.append(ms)
            if not ok:
                errors += 1
    total_s = max(time.perf_counter() - t_start, 1e-6)
    perf = latency_summary(latencies)
    return {
        "total_requests": total_requests,
        "concurrency": concurrency,
        "rps": round(total_requests / total_s, 2),
        "error_rate": round(errors / max(total_requests, 1), 4),
        "latency": perf,
    }


if __name__ == "__main__":
    print(json.dumps(run_local_load_test(), indent=2))
