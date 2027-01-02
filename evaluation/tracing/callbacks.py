"""Simple callback hook collecting eval run events."""

from __future__ import annotations

from typing import Any


class EvalCallbackCollector:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def on_case_end(self, case_id: str, passed: bool, latency_ms: float) -> None:
        self.events.append({"case_id": case_id, "passed": passed, "latency_ms": round(latency_ms, 2)})
