"""Page-aware document chunking and customer-scoped retrieval over uploaded PDFs."""

from __future__ import annotations

import re
from typing import Any

from multimodal_service.schemas import NormalizedEvidence

_WORD_RE = re.compile(r"[A-Za-z0-9_-]{2,}")


def chunk_pdf_pages(parsed_pdf: dict[str, Any], *, file_id: str, customer_id: str, chunk_chars: int = 500) -> list[NormalizedEvidence]:
    chunks: list[NormalizedEvidence] = []
    idx = 0
    for page in parsed_pdf.get("pages", []):
        text = str(page.get("text", "")).strip()
        pnum = int(page.get("page_number", 1))
        if not text:
            continue
        for start in range(0, len(text), chunk_chars):
            part = text[start : start + chunk_chars].strip()
            if not part:
                continue
            idx += 1
            chunks.append(
                NormalizedEvidence(
                    evidence_id=f"{file_id}-p{pnum}-c{idx}",
                    source_file=file_id,
                    modality="pdf",
                    extracted_content=part,
                    page_number=pnum,
                    extraction_method=parsed_pdf.get("extraction_method", "pymupdf_native_text"),
                    customer_id=customer_id,
                    injection_warnings=list(page.get("injection_warnings", [])),
                )
            )
    return chunks


def search_evidence_chunks(
    chunks: list[NormalizedEvidence],
    query: str,
    *,
    customer_id: str,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    q = {m.group(0).lower() for m in _WORD_RE.finditer(query or "")}
    scored: list[tuple[float, NormalizedEvidence]] = []
    for ch in chunks:
        if ch.customer_id != customer_id:
            continue
        d = {m.group(0).lower() for m in _WORD_RE.finditer(ch.extracted_content)}
        overlap = len(q & d) / max(len(q), 1)
        if overlap > 0:
            scored.append((round(overlap, 4), ch))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [{**ch.model_dump(), "score": s} for s, ch in scored[:top_k]]
