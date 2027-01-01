# Session 19 — Advanced Document Indexing & Retrieval Architectures

**Date:** 2027-01-01  
**Project Folder:** `d:\Gen AI\ai_service`

## Goal
Understand how advanced document representations improve **context completeness** without sacrificing **retrieval precision**, by implementing and comparing 7 indexing architectures independently before combining them behind one unified retriever.

## Modules Created (`rag_service/advanced_indexing/`)
- [document_store.py](file:///d:/Gen%20AI/ai_service/rag_service/advanced_indexing/document_store.py) — Shared thread-safe `JsonDocumentStore` (atomic writes), corpus loader with SHA-256 versioning, `split_into_sections()` (folds heading-only stubs into the next real section), SHA-256 + model embedding cache, `jiter`-free `call_indexing_llm()`, centralized execution controls (`MAX_PARENT_CONTEXT_CHARS=4000`, `MAX_EXPANDED_CONTEXT_CHARS=6000`, `MAX_REPRESENTATIONS_PER_DOC=8`, `MAX_SENTENCE_WINDOW_SIZE=5`, `MAX_CONCURRENT_CALLS=4`), and isolated Qdrant / optional NumPy JSON namespaces.
- [parent_child.py](file:///d:/Gen%20AI/ai_service/rag_service/advanced_indexing/parent_child.py) — Child chunks (`400` chars, overlap `50`) indexed for precision; parent blocks (`2000` chars) stored in JSON and deduplicated on retrieval while preserving matched child scores.
- [small_to_big.py](file:///d:/Gen%20AI/ai_service/rag_service/advanced_indexing/small_to_big.py) — `flat_chunk_search()` baseline + `small_to_big_search()` expanding neighboring chunks strictly within the same `document_id` and `section_id`, merging overlapping ranges and trimming overlap seams.
- [sentence_window.py](file:///d:/Gen%20AI/ai_service/rag_service/advanced_indexing/sentence_window.py) — Sentence-level indexing with positional neighbor IDs; `sentence_window_search()` expands `[pos - window_size, pos + window_size]` (`0–5`) and merges overlapping windows.
- [contextual_retrieval.py](file:///d:/Gen%20AI/ai_service/rag_service/advanced_indexing/contextual_retrieval.py) — Cached LLM contextual prefix per chunk with bounded concurrency (`ThreadPoolExecutor(max_workers=4)`), numeric/code policy guard (`validate_contextual_description()`), contextualized dense + `BM25Retriever` hybrid search (RRF). Stores and returns **`original_content`** separately as authoritative evidence.
- [multi_vector.py](file:///d:/Gen%20AI/ai_service/rag_service/advanced_indexing/multi_vector.py) — Indexes `original`, `title`, `summary` (`verified=False`), and `hypothetical_question` (`verified=False`) representations per section (capped at `8`), supports `representation_types` filtering, and uses fair count-invariant parent aggregation (`max` score or best-rank `rrf`). Always returns `original_content`.
- [hierarchical.py](file:///d:/Gen%20AI/ai_service/rag_service/advanced_indexing/hierarchical.py) — 3-level tree (`L1` doc summaries → `L2` section summaries → `L3` original chunks) with top-down filtering, flat `L3` fallback (`used_fallback`), and `explain_raptor()` conceptual overview (no recursive clustering implemented here).
- [retriever.py](file:///d:/Gen%20AI/ai_service/rag_service/advanced_indexing/retriever.py) — Unified `AdvancedIndexingRetriever` (`search()` and `run_rag()`) across all 7 strategies plus `compare_architectures()`.
- [evaluator.py](file:///d:/Gen%20AI/ai_service/rag_service/advanced_indexing/evaluator.py) & [examples.py](file:///d:/Gen%20AI/ai_service/rag_service/advanced_indexing/examples.py) — Reuses `EVAL_DATASET` with source-level (`document_id`) metrics (`P@K`, `R@K`, `MRR`, `nDCG@K`, redundancy, est. tokens, latency, child metrics) plus independently runnable offline demos and cost table.

## New Endpoints (71 total OpenAPI operations)
- `POST /index/parent-child`
- `POST /index/small-to-big`
- `POST /index/sentence-window`
- `POST /index/contextual`
- `POST /index/multi-vector`
- `POST /index/hierarchical`
- `POST /search/architecture`
- `POST /search/architecture/compare`
- `POST /rag/architecture`

## Why Each Design Choice Matters (Learning Summary)
- **Decoupling search unit from returned unit** lets embeddings stay sharp (`400`-char chunks or single sentences) while the LLM receives complete policy conditions and exceptions.
- **Evidence integrity** prevents hallucinated search aids (contextual prefixes, summaries, hypothetical questions) from masquerading as verified CloudDesk policy.
- **Count-invariant aggregation** (`max` or best-rank `rrf`) stops a section with more generated questions from beating a genuinely better-matching section.
- **Version tracking & isolated namespaces** remove stale chunks when documents change without cross-contaminating experiments.

## Verification Results (`test_advanced_indexing.py`, exit code `0`)
- Offline demos passed: range merging (`[(0, 4), (7, 11)]`), contextual policy guard (flagged `90` & `ERR-999`), multi-vector fairness (`P_STRONG` ranked #1 under both `max` and `rrf`), RAPTOR overview, and 7-row cost table.
- Indexed real 7 CloudDesk docs (`D001`–`D007`) using `backend="numpy"`:
  - `parent_child`: 32 parents, 46 vectors (**skip-on-reindex verified**: `indexed_documents=0, skipped_documents=7`).
  - `small_to_big`: 46 vectors.
  - `sentence_window`: 116 sentence vectors (sizes `1, 2, 3, 5` stayed strictly within doc/section bounds).
  - `contextual`: 46 vectors, 46 LLM calls, 26 validation fallbacks caught.
  - `multi_vector`: 160 vectors, 32 LLM calls.
  - `hierarchical`: `L1=7, L2=32, L3=46` (85 vectors).
- **Evidence isolation confirmed:** Contextual markers and multi-vector summary/question markers never leaked into returned `content` or `/rag/architecture` prompt context; dynamic citation validation passed.
- **20-query `EVAL_DATASET` (deterministic local lexical-hash embeddings — NOT live NVIDIA NIM!):**

| Strategy | P@5 | R@5 | MRR | nDCG@5 | Avg Tokens (est) | Redundancy | Vectors |
|---|---:|---:|---:|---:|---:|---:|---:|
| `flat` | 0.3133 | 0.8833 | 0.8750 | 0.8606 | 380.6 | 0.0808 | 46 |
| `parent_child` | 0.3083 | 0.9333 | 0.8850 | 0.8799 | 704.6 | 0.0898 | 46 |
| `small_to_big` | 0.3133 | 0.8833 | 0.8750 | 0.8606 | 571.3 | 0.0901 | 46 |
| `sentence_window` | 0.3700 | 0.9833 | 0.8667 | 0.8962 | 381.9 | 0.0929 | 116 |
| `contextual` | 0.3467 | 0.9333 | 0.9500 | 0.9383 | 384.0 | 0.0934 | 46 |
| `multi_vector` | 0.2875 | 0.8417 | 0.7642 | 0.7468 | 528.0 | 0.0839 | 160 |
| `hierarchical` | 0.0750 | 0.1250 | 0.1250 | 0.1122 | 283.0 | 0.1060 | 85 |

*(Hierarchical scored low specifically because the mock summary function emitted generic text — a concrete demonstration of upper-level routing error dropping relevant documents before Level 3 runs.)*

- All **9** new endpoints returned HTTP `200`; **71** OpenAPI operations registered; `jiter loaded: False`.

## Limitations & Notes
- Live NVIDIA NIM API calls, Qdrant `cygrpc` local mode (blocked by Windows Application Control on this machine), and browser Swagger testing were not performed from the sandbox; all verification used deterministic local hash embeddings + `backend="numpy"`.
- Pre-existing duplicate FastAPI route definitions in `main.py` from prior sessions produced `Duplicate Operation ID` warnings for earlier `/search/*` and `/query/*` routes (left untouched to keep this commit scoped).
