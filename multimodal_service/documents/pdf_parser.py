"""PDF parser using PyMuPDF preserving page-level provenance and detecting scanned PDFs."""

from __future__ import annotations

from typing import Any

from context_engineering.security import detect_injection


class PDFParseError(Exception):
    pass


def parse_pdf_document(pdf_bytes: bytes, *, max_pages: int = 25) -> dict[str, Any]:
    import fitz

    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise PDFParseError(f"Corrupted or unreadable PDF: {type(exc).__name__}") from exc

    try:
        if doc.is_encrypted:
            raise PDFParseError("PDF is encrypted and cannot be parsed automatically.")
        if doc.page_count <= 0:
            raise PDFParseError("PDF contains zero pages.")

        pages: list[dict[str, Any]] = []
        total_chars = 0
        embedded_images = 0
        all_injection_warnings: list[str] = []

        for idx in range(min(doc.page_count, max_pages)):
            page = doc[idx]
            text = page.get_text("text") or ""
            imgs = len(page.get_images(full=True))
            embedded_images += imgs
            total_chars += len(text.strip())
            warnings = detect_injection(text)
            all_injection_warnings.extend(warnings)
            pages.append(
                {
                    "page_number": idx + 1,
                    "text": text.strip(),
                    "char_count": len(text.strip()),
                    "embedded_image_count": imgs,
                    "needs_ocr": len(text.strip()) < 10 and imgs > 0,
                    "injection_warnings": warnings,
                }
            )

        is_scanned = total_chars < 20
        return {
            "page_count": doc.page_count,
            "pages_processed": len(pages),
            "metadata": dict(doc.metadata or {}),
            "embedded_image_count": embedded_images,
            "is_scanned_likely": is_scanned,
            "extraction_method": "pymupdf_native_text",
            "ocr_note": (
                "Little/no selectable text found; OCR or a vision-language model is required (not silently fabricated)."
                if is_scanned
                else "Native selectable PDF text extracted."
            ),
            "injection_warnings": sorted(set(all_injection_warnings)),
            "pages": pages,
            "untrusted_data": True,
        }
    finally:
        doc.close()
