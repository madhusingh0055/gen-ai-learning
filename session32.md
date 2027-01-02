# Session 32 — Multimodal AI

*(Git commit: Session 33)*

## Objective

Extend the CloudDesk AI Customer Support Platform with **multimodal capabilities** (text, image, PDF, audio) inside `multimodal_service/` using **Pillow 13.0.0**, **PyMuPDF 1.28.2**, **FastAPI**, **Pydantic**, and standard-library `wave` — enforcing strict upload security, customer isolation, capability guards, and zero fabricated outputs/confidence values.

---

## Packages Installed

Added to [ai_service/requirements.txt](ai_service/requirements.txt) via `python -m pip`:
- `pillow>=13.0.0,<14.0.0` (installed: `13.0.0`)
- `pymupdf>=1.28.0,<2.0.0` (installed: `1.28.2`)

---

## What Was Built (`multimodal_service/`)

- **Validation & Private Storage (`config.py`, `schemas.py`, `validators.py`, `storage.py`):**
  - Magic-byte inspection (PNG, JPEG, PDF, WAV, MP3), spoofed extension/MIME rejection, image dimensions (`Pillow`), PDF encryption/page limits (`PyMuPDF` + `pypdf` fallback), WAV duration (`wave`).
  - `PrivateFileStore` stores files outside public dirs (`multimodal_service/private_uploads/`, gitignored) with server-generated `mm_*` IDs, SHA-256 hash, retention TTL, cross-customer `403` enforcement, and malware scan hook (`scan_malware_hook`).
- **Vision (`vision/`):**
  - `image_processor.py`: Pillow metadata inspection & base64 data URI encoding.
  - `vision_model.py`: Refuses to send images to text-only models (`VisionCapabilityError`).
  - `screenshot_analyzer.py`: Separates observed content from inferred explanation, extracts error codes (`ERR-401`, etc.), flags prompt injection, matches troubleshooting docs.
  - `image_extractor.py`: Bounded embedded image metadata extraction from PDFs via PyMuPDF.
- **Documents (`documents/`):**
  - `pdf_parser.py`: PyMuPDF native text extraction with page-level provenance, encryption/corruption errors, and scanned-PDF OCR notice.
  - `invoice_parser.py`: Pydantic `InvoiceExtraction`, arithmetic check (`subtotal + tax ≈ total`), marks `missing_fields` without inventing values. *(Fixed `_TOTAL` regex line-start anchor caught by tests so it never matches `Subtotal:`.)*
  - `statement_parser.py`: Flags potential duplicates (date+amount) explicitly noting matching amounts alone are not confirmed double charges.
  - `document_classifier.py`: Deterministic baseline classifier.
  - `document_rag.py`: Page-aware chunking & customer-isolated retrieval returning `NormalizedEvidence`.
- **Audio (`audio/`):**
  - `audio_processor.py`: WAV inspection via `wave`.
  - `transcription.py`: Never fabricates transcripts or confidence values (`confidence=None`).
  - `speech_generation.py`: Playable PCM WAV placeholder explicitly labeled `local_placeholder_wav` when no TTS provider is configured.
- **Embeddings, Agents & Evaluation (`embeddings/`, `agents/`, `evaluation/`):**
  - `image_embeddings.py`: Refuses to encode images with text-only embedding models.
  - `multimodal_agent.py`, `document_agent.py`, `voice_agent.py` (never executes sensitive actions solely from unverified voice instructions).
  - `vision_eval.py`, `document_eval.py`, `audio_eval.py` (`error_code_recall`, `precision_recall`, `word_error_rate`).
- **FastAPI Router (`router.py`, mounted in `ai_service/main.py`):**
  - All 10 endpoints require Bearer auth & customer isolation:
    `POST /multimodal/{upload,analyze-image,analyze-pdf,extract-invoice,analyze-statement,transcribe,synthesize-speech,chat,search-document}` and `GET /multimodal/files/{file_id}`.
- **Docs:** [docs/multimodal_ai.md](docs/multimodal_ai.md) and updated [ai_service/README.md](ai_service/README.md).

---

## Tests Executed & Results

Ran `& "d:\Gen AI\ai_service\.venv\Scripts\python.exe" -m pytest "d:\Gen AI\multimodal_service\tests" -v`:
- **11 passed, 0 failed, 1 warning in 2.44s** (warning is upstream `pymupdf` `typing.ByteString` deprecation).
- Covers `test_uploads.py`, `test_images.py`, `test_pdfs.py`, `test_audio.py`, and `test_integration.py` (real Pillow PNG, PyMuPDF text/scanned/encrypted PDFs, PCM WAV, spoofed extensions, EICAR malware hook, retention expiry, cross-customer `403`, prompt injection in screenshots, invoice arithmetic, duplicate statement detection, multimodal RAG isolation, and FastAPI upload/extract/search/chat/TTS flow).
- Note: Live NVIDIA NIM vision/STT/TTS/multimodal-embedding calls were not executed offline; unit tests used explicit mocks and capability-error assertions.
