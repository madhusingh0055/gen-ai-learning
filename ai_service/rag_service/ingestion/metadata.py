"""Chunk metadata builder with deterministic chunk IDs for citations."""

from __future__ import annotations

from typing import Any

from rag_service.ingestion.chunkers import estimate_token_count


def make_chunk_id(document_id: str, chunk_index: int) -> str:
    """Create a deterministic chunk ID like 'D001-C003'."""
    return f"{document_id}-C{chunk_index:03d}"


def build_chunk_record(
    *,
    document_id: str,
    filename: str,
    page_number: int | None,
    section: str,
    category: str,
    chunk_index: int,
    content: str,
    chunking_strategy: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a standardized chunk dictionary preserving full source attribution."""
    record: dict[str, Any] = {
        "chunk_id": make_chunk_id(document_id, chunk_index),
        "document_id": document_id,
        "filename": filename,
        "page_number": page_number,
        "section": section,
        "category": category,
        "chunk_index": chunk_index,
        "content": content,
        "chunking_strategy": chunking_strategy,
        "character_count": len(content),
        "word_count": len(content.split()),
        "estimated_token_count": estimate_token_count(content),
    }
    if extra:
        record.update(extra)
    return record
