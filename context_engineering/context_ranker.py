"""Deterministic context ranking (never overrides authorization or trust boundaries)."""

from __future__ import annotations

import re
import time

from context_engineering.schemas import ContextItem

_WORD_RE = re.compile(r"[A-Za-z0-9_-]{2,}")
_SOURCE_RELIABILITY = {
    "system": 1.0,
    "developer": 0.95,
    "tools": 0.9,
    "retrieval": 0.8,
    "memory": 0.65,
    "summary": 0.7,
    "conversation": 0.75,
    "user": 0.9,
    "offload_ref": 0.6,
}


def _lexical_overlap(query: str, text: str) -> float:
    q = {m.group(0).lower() for m in _WORD_RE.finditer(query or "")}
    if not q:
        return 0.5
    d = {m.group(0).lower() for m in _WORD_RE.finditer(text or "")}
    return round(len(q & d) / len(q), 4)


def rank_context_items(
    items: list[ContextItem],
    task_query: str,
    *,
    now_ts: float | None = None,
) -> list[ContextItem]:
    """Score items by task relevance, recency, reliability, priority, and token efficiency."""
    now = now_ts if now_ts is not None else time.time()
    scored: list[tuple[float, ContextItem]] = []
    for it in items:
        rel = _lexical_overlap(task_query, it.content)
        age_hours = max(0.0, (now - (it.timestamp or now)) / 3600.0)
        recency = 1.0 / (1.0 + age_hours / 24.0)
        reliability = _SOURCE_RELIABILITY.get(it.source, 0.5)
        dep_importance = it.priority / 10.0
        # Slight penalty for very expensive low-relevance chunks
        cost_factor = 1.0 / (1.0 + max(0, it.estimated_tokens - 100) / 1000.0)

        combined = (
            0.35 * rel
            + 0.15 * recency
            + 0.20 * reliability
            + 0.20 * dep_importance
            + 0.10 * cost_factor
        )
        updated = it.model_copy(update={"relevance_score": round(min(1.0, max(0.0, combined)), 4)})
        scored.append((updated.relevance_score, updated))

    scored.sort(key=lambda pair: (pair[1].mandatory, pair[1].priority, pair[0]), reverse=True)
    return [it for _, it in scored]
