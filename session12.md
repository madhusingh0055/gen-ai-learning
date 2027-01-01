# Session 12 — Qdrant Vector Database Integration

**Date:** 2027-01-01  
**Project Folder:** `d:\Gen AI\ai_service`

## Goal
Extend the AI service with local persistent **Qdrant** vector database integration (`qdrant-client`) using NVIDIA NIM embeddings, covering collections, points, deterministic UUID IDs, batch upserts, metadata filtering, model compatibility checks, indexing pipeline, and brute-force vs. Qdrant comparison—without Docker, external servers, or cloud accounts.

## Installed Packages
- `qdrant-client 1.21.0` (added to `requirements.txt`; `**/qdrant_data/` ignored in root `.gitignore`)

## Changes Made (What, Why & Use)

### 1. [rag_service/vector_store.py](file:///d:/Gen%20AI/ai_service/rag_service/vector_store.py) *(new)*
- Persistent local client (`QdrantClient(path="./qdrant_data")`) reused across requests and closed cleanly via FastAPI `lifespan` on shutdown.
- **Deterministic point IDs** (`doc_id_to_point_id` via UUIDv5): re-indexing the same document overwrites in place instead of creating duplicates.
- Reusable vector DB operations:
  - `create_collection` (dynamic vector size, default `Cosine` distance, educational `HnswConfigDiff`)
  - `list_collections`, `get_collection_info`, `count_points`
  - `upsert_point`, `batch_upsert_points`, `get_point`, `update_document`, `update_metadata`, `delete_point`
  - `build_filter` / `build_filter_spec` demonstrating `Filter`, `FieldCondition`, `MatchValue`, `MatchAny`, `must`, `should`, and `must_not`
  - `search_vectors` using modern **`client.query_points()`** and `search(query, top_k=5, category=None, ...)`
- **Lazy import of `qdrant_client`:** Because `qdrant_client.__init__` eagerly imports `grpcio`/`cygrpc`, importing it lazily keeps all 23 existing endpoints healthy even on Windows machines where Application Control blocks `cygrpc`.

### 2. [rag_service/indexing.py](file:///d:/Gen%20AI/ai_service/rag_service/indexing.py) *(new)*
- `index_documents(force_reindex=False)`: loads & validates `documents.json`, blocks mixing incompatible embedding models unless `force_reindex=True`, reuses cached embeddings, determines vector dimensions dynamically, creates collection, batch upserts points with content hashes, saves `.collection_meta.json`, and returns stats.
- `compare_bruteforce_vs_qdrant()`: embeds the query **once** and measures `embedding_ms`, `bruteforce_ms`, and `qdrant_ms` separately alongside retrieved IDs, scores, and overlap count.

### 3. [schemas.py](file:///d:/Gen%20AI/ai_service/schemas.py), [main.py](file:///d:/Gen%20AI/ai_service/main.py), [rag_service/examples.py](file:///d:/Gen%20AI/ai_service/rag_service/examples.py), [README.md](file:///d:/Gen%20AI/ai_service/README.md)
- Added FastAPI `lifespan` hook closing `QdrantClient` on shutdown.
- Added 7 new endpoints (**30 total operations** across 29 OpenAPI paths):
  - `POST /vector/index`
  - `GET /vector/collections`
  - `GET /vector/collections/info`
  - `POST /vector/search`
  - `GET /vector/documents/{document_id}`
  - `DELETE /vector/documents/{document_id}`
  - `POST /vector/compare`
- Documented KNN, ANN, HNSW (`m`, `ef_construct`, `ef_search`), payload indexing, and the local-mode limitation clearly in `README.md` and `examples.py`.

## Important Environment Limitations Observed
1. **Windows Application Control (`grpcio/cygrpc` DLL block):**
   - `qdrant-client 1.21.0` eagerly imports `grpc` → `grpc._cython.cygrpc`, which is blocked on this machine by Windows Application Control:
     ```text
     ImportError: DLL load failed while importing cygrpc: An Application Control policy has blocked this file.
     ```
   - Because of this, live Qdrant CRUD/search execution tests could **not** complete on this machine. We did **not** spoof `grpc` or tamper with `site-packages` or Windows security policies.
   - Instead, lazy imports protect the other 23 endpoints, and `/vector/*` returns a clear HTTP `503`/`502` message describing the block. On any machine where `grpcio`/`cygrpc` is allowed (e.g., Linux/macOS/Docker or Windows without WDAC blocking `cygrpc`), all `/vector/*` endpoints run directly as written.
2. **Qdrant local mode vs. server mode (HNSW):**
   - Local `QdrantClient(path=...)` persists data to disk but uses exact brute-force scans rather than server-side HNSW graph indexing. True ANN/HNSW latency benchmarks require Qdrant server mode.

## Verification
- Verified `main.app` starts cleanly with **all 30 OpenAPI operations** registered and `jiter loaded: False`.
- Verified offline demos in `rag_service.examples` (math, zero/mismatch errors, `example_hnsw_config()`, `build_filter_spec()`).
- Verified deterministic UUIDv5 IDs (`doc_id_to_point_id`).
- Verified `/vector/collections` returns graceful HTTP `503` when `cygrpc` is blocked rather than crashing the server.
- **Not executed live:** Qdrant point persistence/search/delete experiments (blocked by `cygrpc` Application Control policy) and live NVIDIA NIM embedding calls (outbound network disabled in sandbox + placeholder `NVIDIA_EMBEDDING_MODEL`).
