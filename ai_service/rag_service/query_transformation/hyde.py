"""HyDE — Hypothetical Document Embeddings.

Key concepts for learning:
- Why HyDE works:
  - Short user questions ("What happens if payment fails?") look different from
    declarative policy passages in embedding space.
  - Embedding a generated hypothetical answer puts the search vector closer to
    real answer documents.
- CRITICAL safety rule:
  - The hypothetical document is **generated and UNVERIFIED**.
  - Use it ONLY to retrieve real documents—NEVER inject it as factual evidence
    inside the final RAG prompt!
- Embedding input_type choice:
  - We embed the hypothetical document with `input_type="passage"` (matching
    document space) while embedding the original query with `input_type="query"`.
"""

from __future__ import annotations

from typing import Any

from rag_service.query_transformation.prompts import (
    HYDE_SYSTEM_PROMPT,
    call_transform_llm,
    clip_query,
)


def generate_hypothetical_document_with_meta(query: str) -> dict[str, Any]:
    """Generate a hypothetical passage for embedding-based retrieval only."""
    original = clip_query(query)
    try:
        doc_text, meta = call_transform_llm(
            HYDE_SYSTEM_PROMPT,
            original,
            temperature=0.3,
            max_tokens=200,
        )
        return {
            "original_query": original,
            "hypothetical_document": doc_text.strip(),
            "verified": False,
            "warning": "Generated hypothetical text for retrieval ONLY — not verified CloudDesk policy.",
            "embedding_input_type": "passage",
            "latency_ms": meta["latency_ms"],
            "token_usage": meta["token_usage"],
            "fallback_used": False,
            "fallback_reason": None,
        }
    except Exception as exc:
        return {
            "original_query": original,
            "hypothetical_document": original,
            "verified": False,
            "warning": "Transformation failed; fell back to original query.",
            "embedding_input_type": "query",
            "latency_ms": 0.0,
            "token_usage": None,
            "fallback_used": True,
            "fallback_reason": str(exc),
        }


def generate_hypothetical_document(query: str) -> str:
    """Return a hypothetical document answering `query` (for retrieval only)."""
    return generate_hypothetical_document_with_meta(query)["hypothetical_document"]
