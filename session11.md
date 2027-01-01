# Session 11 — Text Embeddings, Similarity Metrics & Semantic Search

**Date:** 2027-01-01  
**Project Folder:** `d:\Gen AI\ai_service`

## Goal
Implement text embeddings, vector similarity algorithms (native Python and NumPy), an in-memory vector store with local JSON caching and invalidation, semantic search, and keyword search comparison from scratch—before introducing any vector database.

## Installed Packages
- `numpy 2.6.0` (prebuilt wheel for Python 3.15.3)

## Changes Made (What, Why & Use)

### 1. [config.py](file:///d:/Gen%20AI/ai_service/config.py), [.env.example](file:///d:/Gen%20AI/ai_service/.env.example), [requirements.txt](file:///d:/Gen%20AI/ai_service/requirements.txt), [.gitignore](file:///d:/Gen%20AI/.gitignore)
- Added `NVIDIA_EMBEDDING_MODEL=your_supported_embedding_model` (and appended it safely to local `ai_service/.env`) plus `validate_embedding_config()` so embedding endpoints never silently use a chat completion model.
- Added `numpy>=1.26.0` to `requirements.txt` and ignored `**/.embeddings_cache.json` in root `.gitignore`.

### 2. [rag_service/similarity.py](file:///d:/Gen%20AI/ai_service/rag_service/similarity.py)
- Implemented both **native Python** (`*_python`) and **NumPy** vectorized versions of:
  - `dot_product`
  - `vector_magnitude`
  - `normalize_vector`
  - `cosine_similarity`
  - `euclidean_distance`
- Validates empty vectors, zero vectors, and mismatched dimensions (`ValueError`).
- Explains each metric, unit normalization, `O(d)` complexity, and sorting direction (`descending` for cosine/dot, `ascending` for Euclidean).

### 3. [rag_service/embeddings.py](file:///d:/Gen%20AI/ai_service/rag_service/embeddings.py)
- Implements `embed_text(text, input_type="query")`, `embed_documents(texts, input_type="passage", batch_size=16)`, and `print_embedding_summary()`.
- Calls NVIDIA NIM's `/embeddings` endpoint via `client.post(..., cast_to=dict)` (staying `jiter`-free) using `NVIDIA_EMBEDDING_MODEL`.
- Logs model name, count, dimensions, and token usage (never logging API keys).

### 4. [rag_service/documents.json](file:///d:/Gen%20AI/ai_service/rag_service/documents.json)
- Created 30 fictional CloudDesk support documents (`D001`–`D030`) covering refund policies, duplicate payments, failed payments, subscription upgrades/cancellations, password reset, account recovery, app crashes, login errors, features, security, and support.

### 5. [rag_service/semantic_search.py](file:///d:/Gen%20AI/ai_service/rag_service/semantic_search.py)
- Simple in-memory vector store + local JSON cache (`rag_service/.embeddings_cache.json`).
- Automatically invalidates cache whenever `documents.json` SHA-256 hash **or** `NVIDIA_EMBEDDING_MODEL` changes.
- Implements:
  - `semantic_search(query, top_k=5, metric="cosine")` (supports `cosine`, `dot`, `euclidean` with proper sort direction)
  - `keyword_search(query, top_k=5)` (word-overlap scoring)
  - `compare_search(query, top_k=5, metric="cosine")` (side-by-side comparison)

### 6. [rag_service/examples.py](file:///d:/Gen%20AI/ai_service/rag_service/examples.py)
- Offline demos comparing native Python vs. NumPy math, orthogonal vectors, normalization, zero-vector & dimension-mismatch errors.
- `--live` mode running all 10 similarity experiment pairs (including identical, unrelated, paraphrased, negation, and short vs. long) plus keyword vs. semantic comparison.

### 7. [schemas.py](file:///d:/Gen%20AI/ai_service/schemas.py), [main.py](file:///d:/Gen%20AI/ai_service/main.py), [README.md](file:///d:/Gen%20AI/ai_service/README.md)
- Added 5 new endpoints (**23 total endpoints** preserved):
  - `POST /embeddings`
  - `POST /similarity`
  - `POST /search/semantic`
  - `POST /search/keyword`
  - `POST /search/compare`

## Verification (Mock `/embeddings` Server + Real NumPy Math)
Ran `test_rag.py`:
- Verified native Python and NumPy metrics match (`dot=50.0`, `cosine=1.0`, `euclidean=5.0`, orthogonal `cosine=0.0`, normalized magnitude `1.0`).
- Verified zero-vector & dimension-mismatch `ValueError` checks.
- Verified 30 docs loaded, batched embedding (`16 + 14` with `input_type="passage"`), cache hit (0 extra API calls), and cache invalidation on model change (`mock-embed-v1` → `mock-embed-v2`).
- Verified `semantic_search` sort order (`cosine`/`dot` descending, `euclidean` ascending), `keyword_search`, `compare_search`, blank-input `400`, upstream API error `502`, all 23 endpoints in `app.openapi()`, and `jiter loaded: False`.
- **Limitation:** Live NVIDIA NIM embedding calls and browser Swagger testing were not performed from the sandbox because outbound network access is disabled (and `NVIDIA_EMBEDDING_MODEL` in `.env` still holds the placeholder value). Set a supported NVIDIA embedding model (e.g. `nvidia/nv-embedqa-e5-v5`) in `ai_service/.env` and run `python -m rag_service.examples --live` locally.

## Run Locally
```powershell
cd "d:\Gen AI\ai_service"
.\.venv\Scripts\Activate.ps1
python -m rag_service.examples          # offline math & edge cases
python -m rag_service.examples --live   # live NVIDIA NIM experiments
python -m uvicorn main:app --port 8001 --reload
```
Swagger UI: `http://127.0.0.1:8001/docs` → **Embeddings & Search** section
