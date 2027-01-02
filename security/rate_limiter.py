"""In-memory sliding-window rate limiter (local dev only — not multi-instance!)."""

from __future__ import annotations

import threading
import time
from collections import deque

from security.config import DEFAULT_RATE_LIMIT_PER_MINUTE


class RateLimitExceeded(Exception):
    pass


class LocalRateLimiter:
    """Per-actor, per-endpoint rate limiter. Use Redis/API gateway in multi-instance prod."""

    def __init__(self, max_requests: int = DEFAULT_RATE_LIMIT_PER_MINUTE, window_seconds: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def check(self, key: str, *, now: float | None = None) -> None:
        ts = now if now is not None else time.time()
        with self._lock:
            q = self._buckets.setdefault(key, deque())
            cutoff = ts - self.window_seconds
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                raise RateLimitExceeded(f"Rate limit exceeded for '{key}' ({self.max_requests}/{self.window_seconds}s).")
            q.append(ts)


DEFAULT_RATE_LIMITER = LocalRateLimiter()
