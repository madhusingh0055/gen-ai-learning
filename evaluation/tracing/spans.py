"""Lightweight OpenTelemetry-compatible evaluation span recorder."""

from __future__ import annotations

import time
import uuid
from contextlib import contextmanager
from typing import Any, Iterator


class EvalTracer:
    def __init__(self) -> None:
        self.spans: list[dict[str, Any]] = []

    @contextmanager
    def span(self, name: str, **attributes: Any) -> Iterator[dict[str, Any]]:
        rec: dict[str, Any] = {
            "span_id": uuid.uuid4().hex[:10],
            "name": name,
            "attributes": dict(attributes),
            "status": "ok",
            "duration_ms": 0.0,
        }
        t0 = time.perf_counter()
        try:
            yield rec
        except Exception as exc:
            rec["status"] = "error"
            rec["error"] = type(exc).__name__
            raise
        finally:
            rec["duration_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            self.spans.append(rec)
