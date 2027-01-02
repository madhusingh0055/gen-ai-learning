"""Operational FastAPI router: /health/{live,ready,startup}, /metrics (Prometheus), /version."""

from __future__ import annotations

import os
import threading
import time
from typing import Any

from fastapi import APIRouter, FastAPI
from fastapi.responses import PlainTextResponse

from evaluation.metrics.performance import latency_summary

APP_VERSION = os.getenv("CLOUDDESK_VERSION", "1.0.0")
_STARTED_AT = time.time()


class OpsMetrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.request_count = 0
        self.error_count = 0
        self.retry_count = 0
        self.model_calls = 0
        self.tool_calls = 0
        self.latencies_ms: list[float] = []

    def record_request(self, latency_ms: float, *, is_error: bool = False) -> None:
        with self._lock:
            self.request_count += 1
            if is_error:
                self.error_count += 1
            self.latencies_ms.append(latency_ms)
            if len(self.latencies_ms) > 1000:
                del self.latencies_ms[:-1000]

    def prometheus_text(self) -> str:
        with self._lock:
            perf = latency_summary(self.latencies_ms)
            err_rate = (self.error_count / self.request_count) if self.request_count else 0.0
            lines = [
                "# HELP clouddesk_requests_total Total HTTP requests observed.",
                "# TYPE clouddesk_requests_total counter",
                f"clouddesk_requests_total {self.request_count}",
                "# HELP clouddesk_errors_total Total failed requests.",
                "# TYPE clouddesk_errors_total counter",
                f"clouddesk_errors_total {self.error_count}",
                "# HELP clouddesk_error_rate Current error fraction.",
                "# TYPE clouddesk_error_rate gauge",
                f"clouddesk_error_rate {round(err_rate, 4)}",
                "# HELP clouddesk_latency_p50_ms P50 latency in ms.",
                "# TYPE clouddesk_latency_p50_ms gauge",
                f"clouddesk_latency_p50_ms {perf['p50_ms']}",
                "# HELP clouddesk_latency_p95_ms P95 latency in ms.",
                "# TYPE clouddesk_latency_p95_ms gauge",
                f"clouddesk_latency_p95_ms {perf['p95_ms']}",
                "# HELP clouddesk_retries_total Total idempotent retries.",
                "# TYPE clouddesk_retries_total counter",
                f"clouddesk_retries_total {self.retry_count}",
                "# HELP clouddesk_model_calls_total Total model calls.",
                "# TYPE clouddesk_model_calls_total counter",
                f"clouddesk_model_calls_total {self.model_calls}",
                "# HELP clouddesk_tool_calls_total Total tool calls.",
                "# TYPE clouddesk_tool_calls_total counter",
                f"clouddesk_tool_calls_total {self.tool_calls}",
            ]
            return "\n".join(lines) + "\n"


DEFAULT_OPS_METRICS = OpsMetrics()


def build_ops_router() -> APIRouter:
    router = APIRouter(tags=["Operations"])

    @router.get("/health/live")
    def health_live() -> dict[str, str]:
        # Lightweight process liveness check (never calls LLMs!).
        return {"status": "alive"}

    @router.get("/health/ready")
    def health_ready() -> dict[str, Any]:
        return {"status": "ready", "env": os.getenv("APP_ENV", "development")}

    @router.get("/health/startup")
    def health_startup() -> dict[str, Any]:
        return {"status": "started", "uptime_seconds": round(time.time() - _STARTED_AT, 2)}

    @router.get("/metrics", response_class=PlainTextResponse)
    def prometheus_metrics() -> str:
        return DEFAULT_OPS_METRICS.prometheus_text()

    @router.get("/version")
    def version_info() -> dict[str, str]:
        # Never expose API keys, secrets, or tokens here.
        return {
            "service": "CloudDesk AI Support Platform",
            "version": APP_VERSION,
            "environment": os.getenv("APP_ENV", "development"),
        }

    return router


def create_ops_app() -> FastAPI:
    app = FastAPI(title="CloudDesk Ops API", version=APP_VERSION)
    app.include_router(build_ops_router())
    return app
