"""Query decomposition: split complex multi-part questions into subquestions."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from rag_service.query_transformation.prompts import (
    DECOMPOSE_SYSTEM_PROMPT,
    MAX_SUBQUESTIONS,
    call_transform_llm,
    clip_query,
    dedupe_queries,
    parse_json_list_field,
)


class _DecomposePayload(BaseModel):
    subquestions: list[str] = Field(min_length=1)


def decompose_query_with_meta(
    query: str,
    max_subquestions: int = 4,
) -> dict[str, Any]:
    """Decompose a complex question into independent retrieval subquestions."""
    original = clip_query(query)
    capped = max(2, min(max_subquestions, MAX_SUBQUESTIONS))
    try:
        raw, meta = call_transform_llm(
            DECOMPOSE_SYSTEM_PROMPT.format(max_subquestions=capped),
            original,
            temperature=0.0,
            max_tokens=256,
        )
        parsed = _DecomposePayload(
            subquestions=parse_json_list_field(raw, "subquestions")
        )
        subquestions = dedupe_queries(parsed.subquestions, limit=capped) or [original]
        return {
            "original_query": original,
            "subquestions": subquestions,
            "latency_ms": meta["latency_ms"],
            "token_usage": meta["token_usage"],
            "fallback_used": False,
            "fallback_reason": None,
        }
    except Exception as exc:
        return {
            "original_query": original,
            "subquestions": [original],
            "latency_ms": 0.0,
            "token_usage": None,
            "fallback_used": True,
            "fallback_reason": str(exc),
        }


def decompose_query(query: str) -> list[str]:
    """Break a complex question into independent subquestions."""
    return decompose_query_with_meta(query)["subquestions"]
