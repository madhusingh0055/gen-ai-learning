"""Simple background worker abstraction (retries, timeouts, idempotency, failure records)."""

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from typing import Any, Awaitable, Callable

from pydantic import BaseModel, Field


class JobRecord(BaseModel):
    job_id: str = Field(default_factory=lambda: f"job_{uuid.uuid4().hex[:12]}")
    job_type: str
    idempotency_key: str | None = None
    status: str = "queued"  # queued | running | completed | failed
    attempts: int = 0
    max_retries: int = 2
    timeout_seconds: float = 30.0
    result: Any = None
    error: str | None = None
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)


class LocalJobQueue:
    """In-memory learning queue (replace with Redis-backed worker queue in multi-replica prod)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, JobRecord] = {}
        self._by_idem: dict[str, str] = {}

    def submit(
        self,
        job_type: str,
        *,
        idempotency_key: str | None = None,
        max_retries: int = 2,
        timeout_seconds: float = 30.0,
    ) -> tuple[JobRecord, bool]:
        with self._lock:
            if idempotency_key and idempotency_key in self._by_idem:
                existing = self._jobs[self._by_idem[idempotency_key]]
                return existing, True
            rec = JobRecord(
                job_type=job_type,
                idempotency_key=idempotency_key,
                max_retries=max_retries,
                timeout_seconds=timeout_seconds,
            )
            self._jobs[rec.job_id] = rec
            if idempotency_key:
                self._by_idem[idempotency_key] = rec.job_id
            return rec, False

    async def execute(self, job_id: str, fn: Callable[[], Awaitable[Any]]) -> JobRecord:
        with self._lock:
            rec = self._jobs[job_id]
        for attempt in range(rec.max_retries + 1):
            rec.attempts = attempt + 1
            rec.status = "running"
            rec.updated_at = time.time()
            try:
                res = await asyncio.wait_for(fn(), timeout=rec.timeout_seconds)
                rec.status = "completed"
                rec.result = res
                rec.error = None
                rec.updated_at = time.time()
                return rec
            except Exception as exc:
                rec.error = f"{type(exc).__name__}: {exc}"
                rec.updated_at = time.time()
                if attempt < rec.max_retries:
                    await asyncio.sleep(0.05 * (2**attempt))
        rec.status = "failed"
        return rec

    def get(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def queue_depth(self) -> int:
        with self._lock:
            return sum(1 for j in self._jobs.values() if j.status in ("queued", "running"))
