"""Multi-Query Retrieval: expand one question into multiple search perspectives."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from rag_service.query_transformation.prompts import (
    MAX_GENERATED_QUERIES,
    MULTI_QUERY_SYSTEM_PROMPT,
    call_transform_llm,
    clip_query,
    dedupe_queries,
    parse_json_list_field,
)


class _MultiQueryPayload(BaseModel):
    queries: list[str] = Field(min_length=1)


def generate_queries_with_meta(
    query: str,
    num_queries: int = 3,
) -> dict[str, Any]:
    """Generate diverse alternative queries with Pydantic validation and fallback."""
    original = clip_query(query)
    capped = max(1, min(num_queries, MAX_GENERATED_QUERIES))
    try:
        raw, meta = call_transform_llm(
            MULTI_QUERY_SYSTEM_PROMPT.format(num_queries=capped),
            original,
            temperature=0.3,
            max_tokens=256,
        )
        parsed = _MultiQueryPayload(queries=parse_json_list_field(raw, "queries"))
        alternatives = dedupe_queries(
            [q for q in parsed.queries if q.strip().lower() != original.lower()],
            limit=capped,
        )
        return {
            "original_query": original,
            "generated_queries": alternatives,
            "all_queries": [original, *alternatives],
            "latency_ms": meta["latency_ms"],
            "token_usage": meta["token_usage"],
            "fallback_used": False,
            "fallback_reason": None,
        }
    except Exception as exc:
        return {
            "original_query": original,
            "generated_queries": [],
            "all_queries": [original],
            "latency_ms": 0.0,
            "token_usage": None,
            "fallback_used": True,
            "fallback_reason": str(exc),
        }


def generate_queries(query: str, num_queries: int = 3) -> list[str]:
    """Generate up to `num_queries` alternative retrieval queries."""
    return generate_queries_with_meta(query, num_queries=num_queries)["generated_queries"]
