# Session 14 — Document Ingestion & Chunking Pipeline

**Date:** 2027-01-01  
**Project Folder:** `d:\Gen AI\ai_service`

## Goal
Build a complete document ingestion, preprocessing, and multi-strategy chunking pipeline supporting PDF, Markdown, plain text, and JSON documents with deterministic chunk metadata, upload handling, strategy-specific Qdrant collections, and real measured experiments.

## Installed Packages
- `pypdf 7.4.2`
- `langchain-text-splitters 1.2.0`
- `python-multipart 0.0.37`
- Added `**/uploads/` to root `.gitignore`.

## Knowledge Documents Created (`rag_service/knowledge/`)
- `refund_policy.pdf` — real 2-page PDF (`2,619 bytes`) generated cleanly for `pypdf` extraction
- `subscription_policy.md`
- `troubleshooting.txt`
- `billing_policy.md`
- `account_policy.md`
- `product_features.md`

## Modules Created (`rag_service/ingestion/`)
- [loaders.py](file:///d:/Gen%20AI/ai_service/rag_service/ingestion/loaders.py) — PDF (`pypdf`), Markdown, TXT, and JSON loaders returning a common structure (`document_id`, `filename`, `file_type`, `page_number`, `content`, `metadata`); handles empty, corrupted, unsupported, and scanned-PDF-needs-OCR errors cleanly.
- [cleaner.py](file:///d:/Gen%20AI/ai_service/rag_service/ingestion/cleaner.py) — Light preprocessing preserving headings, numbered lists, numbers, punctuation, and policy conditions; includes `compare_cleaning()`.
- [chunkers.py](file:///d:/Gen%20AI/ai_service/rag_service/ingestion/chunkers.py) — All 7 strategies:
  - `fixed` (pure Python slicing)
  - `word` (complete words)
  - `sentence` (sentence boundaries)
  - `recursive` (`RecursiveCharacterTextSplitter`: paragraphs → lines → spaces → chars)
  - `markdown` (`MarkdownHeaderTextSplitter` preserving heading hierarchy as `section`)
  - `token` (clearly labeled `~4 chars/token` estimate when model tokenizer is unavailable)
  - `semantic` (adjacent sentence embeddings + local cache + topic-shift threshold + min/max size)
- [metadata.py](file:///d:/Gen%20AI/ai_service/rag_service/ingestion/metadata.py) — Deterministic chunk IDs (`D001-C001`) with `document_id`, `filename`, `page_number`, `section`, `category`, `chunk_index`, `content`, `chunking_strategy`, `character_count`, `word_count`, and `estimated_token_count`.
- [pipeline.py](file:///d:/Gen%20AI/ai_service/rag_service/ingestion/pipeline.py) — `save_uploaded_file()`, `chunk_document()`, `index_document_chunks()` (separate Qdrant collection per strategy + deletes obsolete chunks for the document before upserting), `compare_chunking_strategies()`, and `compare_rag_chunking()`.

## New Endpoints (39 total OpenAPI operations preserved)
- `POST /documents/upload`
- `POST /documents/chunk`
- `POST /documents/index`
- `POST /documents/compare-chunking`
- `POST /rag/compare-chunking`

## Actual Measured Experiments (`test_ingestion.py`)

### Strategy Comparison on `D002` (`subscription_policy.md`, `chunk_size=500`, `chunk_overlap=100`)

| Strategy | Chunks | Avg Chars | Min | Max | Latency (ms) |
|---|---:|---:|---:|---:|---:|
| `fixed` | 5 | 422.6 | 113 | 500 | 1.28 |
| `word` | 4 | 496.8 | 396 | 561 | 1.09 |
| `sentence` | 5 | 360.8 | 97 | 491 | 1.21 |
| `recursive` | 5 | 360.2 | 255 | 495 | 1.83 |
| `markdown` | 6 | 284.8 | 149 | 464 | 4.53 |
| `token` | 4 | 498.0 | 496 | 500 | 5.19 |

### `chunk_size` × `chunk_overlap` Grid on `D004` (`billing_policy.md`, `recursive`)

| Size | Overlap | Chunks | Avg Chars | Total Chars |
|---:|---:|---:|---:|---:|
| 100 | 0 | 25 | 68.2 | 1704 |
| 100 | 50 | 31 | 78.8 | 2442 (+43% overlap duplication) |
| 250 | 0 | 9 | 191.7 | 1725 |
| 250 | 50 | 10 | 175.6 | 1756 |
| 250 | 100 | 10 | 175.6 | 1756 |
| 250 | 200 | 11 | 177.6 | 1954 |
| 500 | 0 | 5 | 346.2 | 1731 |
| 500 | 50 | 5 | 365.4 | 1827 |
| 500 | 100 | 5 | 365.4 | 1827 |
| 500 | 200 | 5 | 365.4 | 1827 |
| 1000 | 0 | 2 | 868.5 | 1737 |
| 1000 | 200 | 2 | 957.5 | 1915 |
| 2000 | 0 | 1 | 1739.0 | 1739 |

**Key takeaway:** Very small chunks (`100` with `50` overlap) multiply vector count (`31` vs `5` at `500`) and duplicate 43% of characters. Very large chunks (`2000`) eliminate boundary splits entirely but return the whole document for every narrow question. `markdown` keeps heading hierarchy cleanly (`section` metadata) while `recursive` at `500` chars balances coherence and granularity.

## Verification
- Verified all 4 loaders (`refund_policy.pdf` extracted **2 pages**, `page1 chars=760`; `.md`, `.txt`, and 30-doc `documents.json` loaded cleanly).
- Verified `DocumentLoadError` on empty file, corrupted PDF, unsupported `.exe`, and missing file.
- Verified cleaner kept `# Policy`, `30 days`, and `unless abused.` while removing `\r` and excess blank lines.
- Verified all 7 chunking strategies (including `semantic_chunking` with mock embeddings), invalid chunk param rejection (`400`), upload validation, all **39** OpenAPI operations, and `jiter loaded: False`.
- **Limitation:** Live Qdrant indexing (`POST /documents/index`) and live `POST /rag/compare-chunking` remain blocked on this Windows machine by `grpcio/cygrpc` Application Control (see [session12.md](file:///d:/Gen%20AI/session12.md)), and live NVIDIA NIM embedding calls were not run from the sandbox (outbound network disabled).
