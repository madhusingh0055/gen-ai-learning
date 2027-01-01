"""Query rewriting: turns informal/ambiguous input into a clean retrieval query."""

from __future__ import annotations

from typing import Any

from rag_service.query_transformation.prompts import (
    REWRITE_SYSTEM_PROMPT,
    call_transform_llm,
    clip_query,
)


def rewrite_query_with_meta(query: str) -> dict[str, Any]:
    """Rewrite query and return metadata (falls back to original on LLM failure)."""
    original = clip_query(query)
    try:
        rewritten, meta = call_transform_llm(
            REWRITE_SYSTEM_PROMPT,
            original,
            temperature=0.0,
            max_tokens=128,
        )
        rewritten_clean = rewritten.strip().strip('"').strip("'") or original
        return {
            "original_query": original,
            "rewritten_query": rewritten_clean,
            "latency_ms": meta["latency_ms"],
            "token_usage": meta["token_usage"],
            "fallback_used": False,
            "fallback_reason": None,
        }
    except Exception as exc:
        return {
            "original_query": original,
            "rewritten_query": original,
            "latency_ms": 0.0,
            "token_usage": None,
            "fallback_used": True,
            "fallback_reason": str(exc),
        }


def rewrite_query(query: str) -> str:
    """Return a rewritten, retrieval-friendly version of `query`."""
    return rewrite_query_with_meta(query)["rewritten_query"]
