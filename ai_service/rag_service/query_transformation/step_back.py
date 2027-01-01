"""Step-Back Prompting: generate a broader conceptual question for background context."""

from __future__ import annotations

from typing import Any

from rag_service.query_transformation.prompts import (
    STEP_BACK_SYSTEM_PROMPT,
    call_transform_llm,
    clip_query,
)


def generate_step_back_query_with_meta(query: str) -> dict[str, Any]:
    """Generate a broader conceptual question while preserving the original query."""
    original = clip_query(query)
    try:
        step_back, meta = call_transform_llm(
            STEP_BACK_SYSTEM_PROMPT,
            original,
            temperature=0.0,
            max_tokens=128,
        )
        sb_clean = step_back.strip().strip('"').strip("'") or original
        return {
            "original_query": original,
            "step_back_query": sb_clean,
            "all_queries": [original] if sb_clean.lower() == original.lower() else [original, sb_clean],
            "latency_ms": meta["latency_ms"],
            "token_usage": meta["token_usage"],
            "fallback_used": False,
            "fallback_reason": None,
        }
    except Exception as exc:
        return {
            "original_query": original,
            "step_back_query": original,
            "all_queries": [original],
            "latency_ms": 0.0,
            "token_usage": None,
            "fallback_used": True,
            "fallback_reason": str(exc),
        }


def generate_step_back_query(query: str) -> str:
    """Return a broader conceptual step-back question for `query`."""
    return generate_step_back_query_with_meta(query)["step_back_query"]
