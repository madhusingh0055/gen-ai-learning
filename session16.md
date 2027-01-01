# Session 16 — Hybrid Retrieval, Score Normalization & RRF

**Date:** 2027-01-01  
**Project Folder:** `d:\Gen AI\ai_service`

## Goal
Implement hybrid retrieval combining BM25 and dense vector search from scratch—covering score normalization (`min_max`, `z_score`, `l2`), weighted score fusion (`alpha` sweep), Reciprocal Rank Fusion (RRF), weighted RRF, concurrent execution, graceful degradation, `nDCG@K` evaluation, and RAG integration.

## Modules Created (`rag_service/hybrid_retrieval/`)
- [normalization.py](file:///d:/Gen%20AI/ai_service/rag_service/hybrid_retrieval/normalization.py) — `min_max_normalize`, `z_score_normalize`, `l2_normalize` handling empty lists, identical scores, and zero variance (with notes explaining why normalized scores are **not** probabilities).
- [fusion.py](file:///d:/Gen%20AI/ai_service/rag_service/hybrid_retrieval/fusion.py) — `weighted_fusion(sparse, dense, alpha=0.5, normalization="min_max")`:
  - `final_score = alpha * dense + (1 - alpha) * sparse`
  - Endpoint `alpha=0` reproduces pure sparse ranking; `alpha=1` reproduces pure dense ranking.
  - Missing docs receive `0.0` contribution under min-max fusion; deterministic tie-breaking by `chunk_id`.
- [rrf.py](file:///d:/Gen%20AI/ai_service/rag_service/hybrid_retrieval/rrf.py) — `reciprocal_rank_fusion(ranked_results, k=60)` and `weighted_rrf(ranked_results, weights, k=60)` using 1-based ranks, duplicate deduplication, missing-doc zero contribution, and parameter validation. Explains why RRF needs **no** score normalization.
- [retriever.py](file:///d:/Gen%20AI/ai_service/rag_service/hybrid_retrieval/retriever.py) — `HybridRetriever` operating on the **exact same chunk corpus & `chunk_id`s** as BM25, running sparse and dense concurrently via `ThreadPoolExecutor(max_workers=2)`, applying equivalent `category` filters to both retrievers, and gracefully degrading (`degraded=True`) if one retriever fails.
- [evaluator.py](file:///d:/Gen%20AI/ai_service/rag_service/hybrid_retrieval/evaluator.py) — Separate tuning (5 queries) and evaluation (20 queries) splits computing `Precision@K`, `Recall@K`, `Hit Rate@K`, `MRR`, **`nDCG@K`**, and retrieval latency.
- [examples.py](file:///d:/Gen%20AI/ai_service/rag_service/hybrid_retrieval/examples.py) — Standalone demos for normalization, `alpha` sweep, `rrf_k` sweep (`10, 20, 60, 100`), duplicates/conflicts, and weighted RRF.

## New Endpoints (48 total OpenAPI operations preserved)
- `POST /search/hybrid`
- `POST /search/fusion/compare`
- `POST /search/fusion/debug`
- `POST /rag/hybrid`

## Offline Demo Results (`test_hybrid.py`)
- **Normalization on `[2.0, 5.0, 10.0]`:**
  - `min_max`: `[0.0, 0.375, 1.0]`
  - `z_score`: `[-1.1112, -0.202, 1.3132]`
  - `l2`: `[0.1761, 0.4402, 0.8805]`
- **Weighted fusion (`alpha` sweep):**
  - `0.00`: `D007-C001 (1.0)`, `D004-C001 (0.429)`, `D001-C001 (0.0)` (pure sparse)
  - `0.50`: `D004-C001 (0.605)`, `D001-C001 (0.5)`, `D007-C001 (0.5)` (balanced consensus!)
  - `1.00`: `D001-C001 (1.0)`, `D004-C001 (0.781)`, `D002-C001 (0.0)` (pure dense)
- **RRF (`k=60`, deduplicated):** `D001-C001 (0.032266)`, `D004-C001 (0.032258)`, `D007-C001 (0.016393)`, `D002-C001 (0.015873)`
- **Weighted RRF (`[2.0, 1.0]`, `k=60`):** `D004-C001 (0.048387)` overtakes `D001-C001 (0.048139)`

## Verification & Honest Limitation Note
- Verified normalization edge cases, endpoint equivalence (`alpha=0`/`1`), RRF formula (`1/62 + 1/62`), duplicate skipping, metadata filtering, degraded fallback (`dense_backend="qdrant"` cleanly fell back to BM25 with `degraded=True`), `/search/fusion/compare`, `/search/fusion/debug`, `/rag/hybrid`, all **48** OpenAPI operations, and `jiter loaded: False`.
- The sandbox 20-query run executed the evaluator end-to-end against a mock topic-keyword embedding server (`bm25` MRR `0.95` vs mock `dense` MRR `0.525`); **do not** treat mock dense vectors as real NVIDIA NIM retrieval quality—run locally with real `NVIDIA_EMBEDDING_MODEL` for true hybrid-vs-dense comparisons.
