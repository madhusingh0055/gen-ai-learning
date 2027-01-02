"""API reliability primitives (exponential backoff for idempotent calls, circuit breaker)."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Awaitable, Callable


class CircuitBreakerOpenError(Exception):
    pass


class CircuitBreaker:
    def __init__(self, *, failure_threshold: int = 3, reset_seconds: float = 30.0) -> None:
        self.failure_threshold = failure_threshold
        self.reset_seconds = reset_seconds
        self.failures = 0
        self.opened_at: float | None = None

    def allow(self, *, now: float | None = None) -> bool:
        ts = now if now is not None else time.time()
        if self.opened_at is None:
            return True
        if ts - self.opened_at >= self.reset_seconds:
            self.opened_at = None
            self.failures = 0
            return True
        return False

    def record_success(self) -> None:
        self.failures = 0
        self.opened_at = None

    def record_failure(self, *, now: float | None = None) -> None:
        self.failures += 1
        if self.failures >= self.failure_threshold:
            self.opened_at = now if now is not None else time.time()


async def retry_idempotent(
    fn: Callable[[], Awaitable[Any]],
    *,
    is_idempotent: bool,
    max_retries: int = 2,
    base_delay_s: float = 0.05,
    timeout_s: float = 10.0,
    breaker: CircuitBreaker | None = None,
) -> tuple[Any, int]:
    """Retry ONLY idempotent operations with exponential backoff."""
    if breaker is not None and not breaker.allow():
        raise CircuitBreakerOpenError("Circuit breaker is open.")
    attempts_allowed = (max_retries + 1) if is_idempotent else 1
    last_exc: Exception | None = None
    for attempt in range(attempts_allowed):
        try:
            res = await asyncio.wait_for(fn(), timeout=timeout_s)
            if breaker is not None:
                breaker.record_success()
            return res, attempt + 1
        except Exception as exc:
            last_exc = exc
            if breaker is not None:
                breaker.record_failure()
            if attempt + 1 < attempts_allowed:
                await asyncio.sleep(base_delay_s * (2**attempt))
    assert last_exc is not None
    raise last_exc
