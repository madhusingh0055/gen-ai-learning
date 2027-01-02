"""Append-only sanitized security audit log (hash-chained for basic tamper detection)."""

from __future__ import annotations

import hashlib
import threading
from typing import Any

from security.data_protection import redact_dict
from security.schemas import SecurityAuditRecord


class SecurityAuditLog:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: list[SecurityAuditRecord] = []
        self._hashes: list[str] = []

    def record(
        self,
        *,
        request_id: str,
        actor_identity: str,
        action: str,
        decision: str,
        agent_identity: str | None = None,
        resource_ref: str = "",
        approval_ref: str | None = None,
        outcome: str = "recorded",
        error_category: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> SecurityAuditRecord:
        rec = SecurityAuditRecord(
            request_id=request_id,
            actor_identity=actor_identity,
            agent_identity=agent_identity,
            action=action,
            resource_ref=resource_ref,
            decision=decision,
            approval_ref=approval_ref,
            outcome=outcome,
            error_category=error_category,
            metadata=redact_dict(metadata or {}),
        )
        with self._lock:
            prev = self._hashes[-1] if self._hashes else "GENESIS"
            digest = hashlib.sha256(f"{prev}|{rec.model_dump_json()}".encode("utf-8")).hexdigest()
            self._records.append(rec)
            self._hashes.append(digest)
        return rec

    def get_by_request(self, request_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return [r.model_dump() for r in self._records if r.request_id == request_id]

    def verify_integrity(self) -> bool:
        with self._lock:
            prev = "GENESIS"
            for rec, stored_hash in zip(self._records, self._hashes):
                calc = hashlib.sha256(f"{prev}|{rec.model_dump_json()}".encode("utf-8")).hexdigest()
                if calc != stored_hash:
                    return False
                prev = stored_hash
            return True

    def clear(self) -> None:
        with self._lock:
            self._records.clear()
            self._hashes.clear()


DEFAULT_SECURITY_AUDIT = SecurityAuditLog()
