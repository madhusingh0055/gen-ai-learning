# Multimodal AI — CloudDesk Engineering Guide

This guide explains how **text, image, PDF, and audio** processing are integrated into CloudDesk inside `multimodal_service/` using **Pillow 13.0.0**, **PyMuPDF 1.28.2**, **FastAPI**, **Pydantic**, and standard-library `wave` — without inventing model capabilities, confidence values, or extracted fields.

## 1. Secure Upload Validation
- `validate_upload_bytes()` inspects **actual magic bytes** (PNG, JPEG, PDF, WAV, MP3), rejects spoofed extensions/MIME types, checks image dimensions (`Pillow`), PDF encryption & page limits (`PyMuPDF` with `pypdf` fallback), and WAV duration (`wave`).
- Files are stored privately under `multimodal_service/private_uploads/` (gitignored) with server-generated IDs (`mm_*`), retention TTL, cross-customer `403` enforcement, and a malware scan hook (`scan_malware_hook`).

## 2. Vision-Language Models & Screenshot Analysis
- `VisionModel` refuses to send images to text-only models (raises `VisionCapabilityError` unless `NVIDIA_VISION_MODEL` is set).
- `analyze_screenshot()` separates **observed image text** from **inferred troubleshooting**, extracts error codes (`ERR-401`, etc.), flags prompt injection inside screenshots, and matches troubleshooting docs.

## 3. Native PDF Extraction, OCR & Scanned PDFs
- `parse_pdf_document()` uses **PyMuPDF (`fitz`)** to extract page-level text, metadata, and embedded image counts.
- Prefers native text extraction; when selectable text is absent, explicitly flags `is_scanned_likely=True` and reports that OCR/VLM is required (never silently fabricates text).

## 4. Invoice & Statement Understanding
- `extract_invoice_from_text()` returns a Pydantic `InvoiceExtraction`, checks arithmetic (`subtotal + tax ≈ total`), and lists `missing_fields` rather than inventing values.
- `analyze_statement_text()` flags entries sharing date+amount as **potential duplicates** with an explicit warning that matching amounts alone are not confirmed double charges.

## 5. Multimodal Embeddings & RAG
- `embed_image()` refuses to encode images with text-only embedding models (`NVIDIA_MULTIMODAL_EMBEDDING_MODEL` required).
- `chunk_pdf_pages()` preserves page provenance (`page_number`) and strict `customer_id` isolation inside `NormalizedEvidence`.

## 6. Audio (STT & TTS) & Voice Safety
- `transcribe_audio_bytes()` never fabricates transcripts or confidence values (`confidence=None` when unavailable).
- `synthesize_speech()` generates a valid PCM WAV placeholder when `NVIDIA_TTS_URL` is unconfigured, explicitly labeled `local_placeholder_wav`.
- Voice agent never executes sensitive financial actions solely from an unverified voice instruction.

## 7. Security & Interview Questions
- **Threat model:** Treat extracted text from screenshots, PDFs, and audio as **untrusted data** (`trust_level="untrusted_data"`). Never execute embedded instructions or expose public file URLs.
- **Interview Qs:**
  1. Why must you inspect magic bytes instead of trusting `Content-Type` or filename?
  2. When should you prefer native PDF extraction over OCR or a VLM?
  3. Why can't text embedding models directly embed images?
  4. Why shouldn't an invoice extractor invent missing tax/subtotal values?
  5. Why should matching dates and amounts on a bank statement be flagged as *potential* duplicates instead of confirmed double charges?
