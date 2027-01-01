# Session 15 — Sparse Retrieval, Inverted Index, TF-IDF & BM25

**Date:** 2027-01-01  
**Project Folder:** `d:\Gen AI\ai_service`

## Goal
Implement traditional lexical information retrieval algorithms (**tokenizer, inverted index, TF/IDF variants, TF-IDF cosine retrieval, and BM25 Okapi**) from scratch, compare with `rank_bm25` / `scikit-learn`, run BM25 `k1`/`b` parameter sweeps, and evaluate 20 queries with `Precision@K`, `Recall@K`, `Hit Rate@K`, and `MRR`.

## Installed Packages & New Knowledge Doc
- Installed `scikit-learn 1.10.0`, `scipy 1.18.1`, `rank-bm25 0.2.2` (added to `requirements.txt`).
- Added [technical_codes.md](file:///d:/Gen%20AI/ai_service/rag_service/knowledge/technical_codes.md) (`D007`) containing `ERR-401`, `ERR-503`, `PAY-102`, `PAY-103`, `PLAN-FREE`/`PLAN-BASIC`/`PLAN-PRO`/`PLAN-ENT`, `v4.2.1`, and config variables.

## Modules Created (`rag_service/sparse_retrieval/`)
- [tokenizer.py](file:///d:/Gen%20AI/ai_service/rag_service/sparse_retrieval/tokenizer.py) — Lowercase tokenizer preserving identifiers (`ERR-401`, `PAY-102`, `cust_001`, `v4.2.1`), optional stop-words & stemming, TF variants (raw, normalized, logarithmic, saturated), vocabulary builder.
- [inverted_index.py](file:///d:/Gen%20AI/ai_service/rag_service/sparse_retrieval/inverted_index.py) — Posting lists, DF, doc lengths, avgdl, candidate retrieval, lookup vs. full-scan timing.
- [tfidf.py](file:///d:/Gen%20AI/ai_service/rag_service/sparse_retrieval/tfidf.py) — `term_frequency`, `inverse_document_frequency` (standard & smoothed), scratch `TFIDFRetriever`, and `SklearnTFIDFRetriever` comparison wrapper.
- [bm25.py](file:///d:/Gen%20AI/ai_service/rag_service/sparse_retrieval/bm25.py) — Scratch `BM25Retriever` (Lucene-style non-negative IDF `log((N - df + 0.5)/(df + 0.5) + 1)`) and `RankBM25Retriever` wrapper (`rank_bm25.BM25Okapi`).
- [retriever.py](file:///d:/Gen%20AI/ai_service/rag_service/sparse_retrieval/retriever.py) — Reuses `D001`–`D007` chunks, rebuilds automatically when source content hash changes, exposes `search_tfidf`, `search_bm25`, `get_vocabulary_stats`, `get_term_info`, `compare_all_retrievers`.
- [benchmark.py](file:///d:/Gen%20AI/ai_service/rag_service/sparse_retrieval/benchmark.py) — 20-query eval dataset (`Precision@K`, `Recall@K`, `Hit Rate@K`, `MRR`) + `k1`/`b` sweep.
- [examples.py](file:///d:/Gen%20AI/ai_service/rag_service/sparse_retrieval/examples.py) — Independently executable runner covering all demos.

## New Endpoints (44 total OpenAPI operations preserved)
- `POST /search/tfidf`
- `POST /search/bm25`
- `GET /search/vocabulary`
- `GET /search/term/{term}`
- `POST /search/compare-all` (keyword, TF-IDF, BM25, dense Qdrant; notes not to compare raw scores across scales)

## Actual Measured Results (`test_sparse.py`)

### Corpus & IDF Values (`35` chunks, `641` vocab terms, `avg_doc_length = 43.6`, `index_build_ms = 10.15 ms`)

| Term | DF | Standard IDF | Smoothed IDF | BM25 IDF |
|---|---:|---:|---:|---:|
| `the` (stopword) | 0 | 0.000 | 4.584 | 4.277 |
| `payment` | 13 | 0.990 | 1.944 | 0.981 |
| `customer` | 7 | 1.609 | 2.504 | 1.569 |
| `refund` | 7 | 1.609 | 2.504 | 1.569 |
| `ERR-401` | 1 | 3.555 | 3.890 | 3.178 |

### Inverted Index Lookup vs. Full Scan (200 docs)
- Term `refund` (29 matches, identical result): **`7.1 µs` (inverted index)** vs. **`19.6 µs` (full scan)** (`2.76x` faster).

### TF Saturation (`k1 = 1.5`, +50 other words)
- `count=1`: raw `1.0` | log `1.000` | saturated `1.000`
- `count=3`: raw `3.0` | log `2.099` | saturated `1.667`
- `count=10`: raw `10.0` | log `3.303` | saturated `2.174`
- `count=30`: raw `30.0` | log `4.401` | saturated `2.381`

### BM25 `k1` / `b` Sweep (`"ERR-401 duplicate payment"`)
- Increasing `k1` (`0.5 → 3.0` at `b=0.75`) raises the influence of repeated terms (`D007-C001`: `4.19 → 6.94`).
- Increasing `b` (`0.00 → 1.00` at `k1=1.5`) **flipped rank #2**: shorter chunk `D007-C003` overtook `D001-C002` (`3.93 → 4.25`).

### Exact vs. Paraphrase Queries
- Exact identifiers (`ERR-401`, `PAY-102`) both hit **`D007`** at rank 1.
- Paraphrases (`"I cannot access my account"`, `"How do I recover my credentials?"`) returned `D002` instead of `D005` — illustrating why lexical search alone misses synonyms.

### 20-Query Evaluation (`K = 3`)

| Retriever | P@3 | R@3 | Hit@3 | MRR | Total (ms) | Avg (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `keyword` | 0.6417 | 0.9750 | 1.0000 | 1.0000 | 490.53 | 24.526 |
| `tfidf` | 0.6417 | 1.0000 | 1.0000 | 1.0000 | 515.99 | 25.800 |
| `bm25` | 0.6167 | 1.0000 | 1.0000 | 1.0000 | 686.12 | 34.306 |

*(Note: Avg ms above includes `ensure_sparse_indexes()` chunk-hash checks in this small local run.)*

## Environment Limitations Observed
- `scipy` / `scikit-learn` triggered Windows Application Control DLL blocks on `numpy.random._philox` / `_sfc64` on this machine. The optional `sklearn` demo catches `ImportError` gracefully while scratch `TFIDFRetriever`, `BM25Retriever`, and `rank_bm25.BM25Okapi` all executed cleanly.
- Dense Qdrant comparison in `POST /search/compare-all` reports the `cygrpc` Application Control error gracefully (see [session12.md](file:///d:/Gen%20AI/session12.md)).

## Verification
- All assertions in `test_sparse.py` passed, all **44** OpenAPI operations registered, and `jiter loaded: False`.
