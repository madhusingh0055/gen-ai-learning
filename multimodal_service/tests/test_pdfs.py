"""PDF parsing (text, scanned, encrypted, corrupted), invoice extraction, statement & RAG tests."""

from __future__ import annotations

import fitz
import pytest

from multimodal_service.documents.document_classifier import classify_document
from multimodal_service.documents.document_rag import chunk_pdf_pages, search_evidence_chunks
from multimodal_service.documents.invoice_parser import extract_invoice_from_text
from multimodal_service.documents.pdf_parser import PDFParseError, parse_pdf_document
from multimodal_service.documents.statement_parser import analyze_statement_text
from multimodal_service.evaluation.document_eval import precision_recall
from multimodal_service.validators import UploadValidationError, validate_upload_bytes


def _make_pdf(text: str, *, encrypt: bool = False) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    if text:
        page.insert_text((72, 72), text)
    if encrypt:
        raw = doc.tobytes(encryption=fitz.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw="user")
    else:
        raw = doc.tobytes()
    doc.close()
    return raw


def test_corrupted_and_encrypted_pdf_rejected() -> None:
    with pytest.raises(UploadValidationError) as exc:
        validate_upload_bytes(b"%PDF-1.4\nnot-a-valid-pdf", "bad.pdf")
    assert exc.value.code == "corrupted_pdf"

    enc = _make_pdf("secret", encrypt=True)
    with pytest.raises(UploadValidationError) as exc2:
        validate_upload_bytes(enc, "enc.pdf")
    assert exc2.value.code == "encrypted_pdf"
    with pytest.raises(PDFParseError, match="encrypted"):
        parse_pdf_document(enc)


def test_scanned_pdf_flags_ocr_needed() -> None:
    blank_pdf = _make_pdf("")
    parsed = parse_pdf_document(blank_pdf)
    assert parsed["is_scanned_likely"] is True
    assert "OCR" in parsed["ocr_note"]


def test_invoice_extraction_valid_mismatch_and_missing_fields() -> None:
    good_text = (
        "Invoice Number: INV-900\n"
        "Invoice Date: 2026-12-01\n"
        "Customer ID: cust_001\n"
        "Merchant: CloudDesk Inc\n"
        "Pro Plan 1 x 49.00 = 49.00\n"
        "Subtotal: USD 49.00\n"
        "Tax: USD 5.00\n"
        "Total: USD 54.00\n"
    )
    inv = extract_invoice_from_text(good_text)
    assert inv.invoice_number == "INV-900"
    assert inv.arithmetic_valid is True
    assert inv.missing_fields == []
    assert classify_document(good_text)["category"] == "invoice"

    bad_text = "Invoice Number: INV-901\nSubtotal: USD 49.00\nTax: USD 5.00\nTotal: USD 99.00\n"
    bad_inv = extract_invoice_from_text(bad_text)
    assert bad_inv.arithmetic_valid is False
    assert "customer_id" in bad_inv.missing_fields
    assert any("mismatch" in w.lower() for w in bad_inv.warnings)


def test_statement_duplicate_detection_and_page_aware_rag() -> None:
    stmt_text = (
        "Payment Statement\n"
        "2026-12-01 CloudDesk Pro USD 49.00\n"
        "2026-12-01 CloudDesk Pro USD 49.00\n"
        "2026-11-01 CloudDesk Pro USD 49.00\n"
    )
    analysis = analyze_statement_text(stmt_text)
    assert analysis.transaction_count == 3
    assert len(analysis.potential_duplicates) == 1
    assert any("NOT confirmed" in w for w in analysis.warnings)
    pr = precision_recall({"2026-12-01:49.0"}, {"2026-12-01:49.0"})
    assert pr == {"precision": 1.0, "recall": 1.0}

    pdf = _make_pdf("Duplicate charge refund eligibility policy under CloudDesk.")
    parsed = parse_pdf_document(pdf)
    chunks = chunk_pdf_pages(parsed, file_id="mm_1", customer_id="cust_001")
    assert search_evidence_chunks(chunks, "duplicate refund", customer_id="cust_001")
    assert search_evidence_chunks(chunks, "duplicate refund", customer_id="cust_002") == []
