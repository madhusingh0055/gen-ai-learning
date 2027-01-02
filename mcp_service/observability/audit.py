"""Sanitized structured audit logging (never stores credentials or tokens)."""

from __future__ import annotations

import threading
import time
import uuid
from typing import Any

from pydantic import BaseModel, Field

_FORBIDDEN_KEYS = {"token", "access_token", "authorization", "password", "secret", "api_key"}


def _sanitize(meta: dict[str, Any] | None) -> dict[str, Any]:
    if not meta:
        return {}
    out: dict[str, Any] = {}
    for k, v in meta.items():
        if k.lower() in _FORBIDDEN_KEYS:
            out[k] = "[REDACTED]"
        elif isinstance(v, dict):
            out[k] = _sanitize(v)
        else:
            out[k] = v
    return out


class AuditRecord(BaseModel):
    audit_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    timestamp: float = Field(default_factory=time.time)
    request_id: str
    correlation_id: str
    actor: str
    server: str
    tool: str
    decision: str  # allowed | denied | error | approval_required
    reason: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class AuditLogger:
    def __init__(self, max_entries: int = 1000) -> None:
        self._lock = threading.Lock()
        self._records: list[AuditRecord] = []
        self._max_entries = max_entries

    def log(
        self,
        *,
        request_id: str,
        correlation_id: str,
        actor: str,
        server: str,
        tool: str,
        decision: str,
        reason: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AuditRecord:
        rec = AuditRecord(
            request_id=request_id,
            correlation_id=correlation_id,
            actor=actor,
            server=server,
            tool=tool,
            decision=decision,
            reason=reason,
            metadata=_sanitize(metadata),
        )
        with self._lock:
            self._records.append(rec)
            if len(self._records) > self._max_entries:
                del self._records[: -self._max_entries]
        return rec

    def list_records(self, *, request_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            items = self._records if request_id is None else [r for r in self._records if r.request_id == request_id]
            return [r.model_dump() for r in items]

    def clear(self) -> None:
        with self._lock:
            self._records.clear()


DEFAULT_AUDIT_LOGGER = AuditLogger()
