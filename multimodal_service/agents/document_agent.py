"""Document analysis agent (invoice, statement, PDF provenance)."""

from __future__ import annotations

from typing import Any

from multimodal_service.documents.document_classifier import classify_document
from multimodal_service.documents.invoice_parser import extract_invoice_from_text
from multimodal_service.documents.pdf_parser import parse_pdf_document
from multimodal_service.documents.statement_parser import analyze_statement_text


def analyze_document_bytes(
    pdf_bytes: bytes,
    *,
    customer_id: str,
    backend_payments: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    parsed = parse_pdf_document(pdf_bytes)
    full_text = "\n\n".join(p["text"] for p in parsed["pages"])
    classification = classify_document(full_text, modality="pdf")

    result: dict[str, Any] = {
        "customer_id": customer_id,
        "classification": classification,
        "pdf": parsed,
        "invoice": None,
        "statement": None,
        "untrusted_data": True,
    }
    if classification["category"] == "invoice":
        result["invoice"] = extract_invoice_from_text(full_text).model_dump()
    elif classification["category"] == "payment_statement":
        result["statement"] = analyze_statement_text(full_text, backend_payments=backend_payments).model_dump()
    return result
