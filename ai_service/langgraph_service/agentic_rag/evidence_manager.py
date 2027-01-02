"""Centralized EvidenceManager for provenance, dedupe, prioritization & conflict checks.

Key principles:
- Separates static company `knowledge` policies from current `business_api` records.
- NEVER stores generated summaries, hypothetical docs, or plans as authoritative evidence.
- Enforces deterministic context-budget clipping.
"""

from __future__ import annotations

import re
import time
from typing import Any

from rag_service.ingestion.chunkers import estimate_token_count


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def make_evidence_item(
    *,
    evidence_id: str,
    source_type: str,
    source_id: str,
    content: str,
    retrieval_strategy: str,
    relevance_score: float = 0.0,
    chunk_id: str | None = None,
    subquestion_id: str | None = None,
) -> dict[str, Any]:
    return {
        "evidence_id": evidence_id,
        "source_type": source_type,  # "knowledge" | "business_api"
        "source_id": source_id,
        "chunk_id": chunk_id,
        "content": content,
        "retrieval_strategy": retrieval_strategy,
        "relevance_score": round(float(relevance_score), 6),
        "subquestion_id": subquestion_id,
        "retrieved_at": _utc_now(),
        "authoritative": True,
    }


def normalize_evidence_items(raw_items: list[dict[str, Any]], *, prefix: str = "E") -> list[dict[str, Any]]:
    """Assign deterministic evidence IDs, deduplicate, and prioritize higher scores."""
    deduped: dict[str, dict[str, Any]] = {}
    for item in raw_items:
        if item.get("authoritative") is False:
            continue
        key = str(
            item.get("chunk_id")
            or f"{item.get('source_type', 'knowledge')}:{item.get('source_id', '')}:{str(item.get('content', ''))[:80]}"
        )
        if key not in deduped or float(item.get("relevance_score", 0.0)) > float(deduped[key].get("relevance_score", 0.0)):
            deduped[key] = dict(item)

    ordered = sorted(
        deduped.values(),
        key=lambda d: (
            0 if d.get("source_type") == "business_api" else 1,
            -float(d.get("relevance_score", 0.0)),
            str(d.get("source_id", "")),
        ),
    )
    for idx, entry in enumerate(ordered, start=1):
        entry["evidence_id"] = f"{prefix}{idx:03d}"
    return ordered


def detect_simple_contradictions(evidence: list[dict[str, Any]]) -> list[str]:
    """Flag numeric day-window conflicts across policy evidence (e.g. 30 days vs 14 days)."""
    day_claims: dict[str, set[str]] = {}
    pattern = re.compile(r"\b(\d+)\s+days?\b", re.IGNORECASE)
    for item in evidence:
        if item.get("source_type") != "knowledge":
            continue
        src = str(item.get("source_id") or item.get("evidence_id"))
        for num in pattern.findall(str(item.get("content", ""))):
            day_claims.setdefault(num, set()).add(src)
    if len(day_claims) >= 2:
        summary = ", ".join(f"{n} days ({sorted(srcs)})" for n, srcs in sorted(day_claims.items()))
        return [f"Multiple day-window figures found across policy excerpts: {summary}"]
    return []


def format_evidence_context(
    evidence: list[dict[str, Any]],
    *,
    max_chars: int = 4500,
) -> tuple[str, list[dict[str, Any]]]:
    """Build context string clearly separating business records from static policies."""
    blocks: list[str] = []
    included: list[dict[str, Any]] = []
    used = 0
    for item in evidence:
        if item.get("authoritative") is False:
            continue
        label = "LIVE CUSTOMER RECORD" if item.get("source_type") == "business_api" else "COMPANY POLICY"
        block = (
            f"[{item['evidence_id']} | {label} | Source: {item['source_id']} | "
            f"via {item.get('retrieval_strategy', 'unknown')}]\n"
            f"{item.get('content', '')}"
        )
        if used + len(block) > max_chars and included:
            break
        blocks.append(block)
        included.append(item)
        used += len(block) + 2
    return "\n\n".join(blocks), included


def evidence_summary_stats(evidence: list[dict[str, Any]]) -> dict[str, Any]:
    joined = "\n".join(str(e.get("content", "")) for e in evidence)
    return {
        "total_items": len(evidence),
        "knowledge_items": sum(1 for e in evidence if e.get("source_type") == "knowledge"),
        "business_items": sum(1 for e in evidence if e.get("source_type") == "business_api"),
        "estimated_tokens": estimate_token_count(joined),
        "contradictions": detect_simple_contradictions(evidence),
    }
