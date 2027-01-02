"""Semantic memory store with customer isolation, deduplication, expiry & untrusted tagging.

Distinguishes the 4 memory types:
- conversation: short-term turns in the current chat
- episodic: past support events/investigations for this customer
- semantic: durable preferences/facts about this customer
- procedural: reusable troubleshooting/workflow steps
"""

from __future__ import annotations

import hashlib
import math
import re
import time
import uuid
from typing import Literal

from context_engineering.schemas import MemoryRecord

_WORD_RE = re.compile(r"[A-Za-z0-9_-]{2,}")


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.strip().lower().encode("utf-8")).hexdigest()[:16]


def _bow_cosine(a: str, b: str) -> float:
    ta = [m.group(0).lower() for m in _WORD_RE.finditer(a)]
    tb = [m.group(0).lower() for m in _WORD_RE.finditer(b)]
    if not ta or not tb:
        return 0.0
    ca: dict[str, int] = {}
    cb: dict[str, int] = {}
    for w in ta:
        ca[w] = ca.get(w, 0) + 1
    for w in tb:
        cb[w] = cb.get(w, 0) + 1
    dot = sum(v * cb.get(k, 0) for k, v in ca.items())
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    return round(dot / (na * nb), 4) if (na and nb) else 0.0


class SemanticMemoryStore:
    """In-memory semantic store (pluggable embedder; customer-isolated by design)."""

    def __init__(self) -> None:
        self._records: list[MemoryRecord] = []

    def add(
        self,
        *,
        customer_id: str,
        memory_type: Literal["conversation", "episodic", "semantic", "procedural"],
        content: str,
        tags: list[str] | None = None,
        ttl_seconds: float | None = None,
    ) -> MemoryRecord:
        h = _hash_text(content)
        # Deduplicate per customer + memory_type + content hash
        for existing in self._records:
            if existing.customer_id == customer_id and existing.memory_type == memory_type and existing.content_hash == h:
                return existing

        now = time.time()
        rec = MemoryRecord(
            memory_id=uuid.uuid4().hex[:12],
            customer_id=customer_id,
            memory_type=memory_type,
            content=content.strip(),
            tags=list(tags or []),
            created_at=now,
            expires_at=(now + ttl_seconds) if ttl_seconds is not None else None,
            content_hash=h,
            untrusted_data=True,
        )
        self._records.append(rec)
        return rec

    def retrieve(
        self,
        *,
        customer_id: str,
        query: str,
        memory_type: str | None = None,
        top_k: int = 5,
        now_ts: float | None = None,
    ) -> list[dict]:
        now = now_ts if now_ts is not None else time.time()
        hits: list[tuple[float, MemoryRecord]] = []
        for rec in self._records:
            # Strict customer isolation
            if rec.customer_id != customer_id:
                continue
            # Expiry check
            if rec.expires_at is not None and rec.expires_at <= now:
                continue
            if memory_type and rec.memory_type != memory_type:
                continue
            score = _bow_cosine(query, rec.content + " " + " ".join(rec.tags))
            if score > 0:
                hits.append((score, rec))
        hits.sort(key=lambda x: (x[0], x[1].created_at), reverse=True)
        return [
            {**rec.model_dump(), "score": score, "untrusted_data": True}
            for score, rec in hits[:top_k]
        ]


DEFAULT_MEMORY_STORE = SemanticMemoryStore()
