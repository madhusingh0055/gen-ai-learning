"""Deterministic baseline document classifier."""

from __future__ import annotations

from multimodal_service.schemas import DocCategory


def classify_document(text: str, *, modality: str = "pdf") -> dict:
    if modality == "image":
        return {"category": "support_screenshot", "confidence": 0.75, "method": "modality_heuristic"}
    lower = (text or "").lower()
    if "invoice" in lower and ("subtotal" in lower or "total" in lower):
        return {"category": "invoice", "confidence": 0.9, "method": "keyword_rule"}
    if "statement" in lower or ("transactions" in lower and "date" in lower):
        return {"category": "payment_statement", "confidence": 0.85, "method": "keyword_rule"}
    if "refund" in lower and ("confirmed" in lower or "approved" in lower or "processed" in lower):
        return {"category": "refund_confirmation", "confidence": 0.85, "method": "keyword_rule"}
    if lower.strip():
        return {"category": "general_document", "confidence": 0.5, "method": "fallback"}
    return {"category": "unknown", "confidence": 0.0, "method": "empty"}
