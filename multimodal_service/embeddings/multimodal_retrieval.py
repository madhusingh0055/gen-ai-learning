"""Multimodal retrieval combining page-aware PDF chunks & customer isolation."""

from __future__ import annotations

from typing import Any

from multimodal_service.documents.document_rag import search_evidence_chunks
from multimodal_service.schemas import NormalizedEvidence


def retrieve_multimodal_evidence(
    evidence_pool: list[NormalizedEvidence],
    query: str,
    *,
    customer_id: str,
    modality: str | None = None,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    filtered = [e for e in evidence_pool if (modality is None or e.modality == modality)]
    return search_evidence_chunks(filtered, query, customer_id=customer_id, top_k=top_k)
