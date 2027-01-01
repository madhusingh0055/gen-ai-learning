# Session 17 — Advanced Retrieval, Cross-Encoder Reranking, MMR & Deduplication

**Date:** 2027-01-01  
**Project Folder:** `d:\Gen AI\ai_service`

## Goal
Build a two-stage advanced retrieval pipeline combining hybrid search (Stage 1), NVIDIA NIM cross-encoder reranking (Stage 2), exact/near-duplicate deduplication, and Maximal Marginal Relevance (MMR) diversity selection—plus full RAG integration.

## Config Changes
- Added `NVIDIA_RERANK_MODEL` and `NVIDIA_RERANK_URL` + `validate_rerank_config()` in [config.py](file:///d:/Gen%20AI/ai_service/config.py) and [.env.example](file:///d:/Gen%20AI/ai_service/.env.example) (and appended placeholders safely to local `ai_service/.env`).
- Kept reranking separate from `/v1/chat/completions` and `/v1/embeddings`.

## Modules Created (`rag_service/advanced_retrieval/`)
- [bi_encoder.py](file:///d:/Gen%20AI/ai_service/rag_service/advanced_retrieval/bi_encoder.py) — Educational bi-encoder demo reusing `embed_text` / `embed_documents` and `cosine_similarity`.
- [cross_encoder.py](file:///d:/Gen%20AI/ai_service/rag_service/advanced_retrieval/cross_encoder.py) — Dedicated HTTPX client for NVIDIA NIM reranking (`model`, `query: {text}`, `passages: [{text}]`), timeout & max-passage length guards, raising explicit `RerankError` on failure (never substituting cosine similarity).
- [reranker.py](file:///d:/Gen%20AI/ai_service/rag_service/advanced_retrieval/reranker.py) — `two_stage_rerank()` preserving `original_rank`, `original_score`, `rerank_score`, `final_rank`, with optional explicit degraded fallback (`degraded=True`, `rerank_score=None`).
- [mmr.py](file:///d:/Gen%20AI/ai_service/rag_service/advanced_retrieval/mmr.py) — `maximal_marginal_relevance()` from scratch (`lambda * rel - (1 - lambda) * max_sim`), picking top-relevant doc first, supporting normalized reranker relevance scores, plus `average_pairwise_similarity()`.
- [deduplication.py](file:///d:/Gen%20AI/ai_service/rag_service/advanced_retrieval/deduplication.py) — Chunk-ID, exact SHA-256 hash, and near-duplicate cosine similarity deduplication (high default threshold `0.96` so distinct policy exceptions stay preserved).
- [pipeline.py](file:///d:/Gen%20AI/ai_service/rag_service/advanced_retrieval/pipeline.py) — `AdvancedRetriever` supporting all 5 modes (`dense`, `hybrid`, `hybrid_rerank`, `hybrid_mmr`, `hybrid_rerank_mmr`) and reusing stored chunk embeddings.
- [evaluator.py](file:///d:/Gen%20AI/ai_service/rag_service/advanced_retrieval/evaluator.py) — Computes `Precision@K`, `Recall@K`, `MRR`, `nDCG@K`, `avg_pairwise_similarity`, `avg_duplicate_rate`, and `avg_context_tokens_est`.
- [examples.py](file:///d:/Gen%20AI/ai_service/rag_service/advanced_retrieval/examples.py) — Offline MMR lambda sweep and deduplication demos.

## New Endpoints (53 total OpenAPI operations preserved)
- `POST /search/rerank`
- `POST /search/mmr`
- `POST /search/advanced`
- `POST /search/rerank/compare`
- `POST /rag/advanced`

## Offline Demo & Verification Results (`test_advanced.py`)

### MMR Lambda Sweep (Relevance vs. Diversity)
- `lambda=1.00`: `['C1', 'C2', 'C3']`, `avg_pairwise_sim=0.9077`
- `lambda=0.75`: `['C1', 'C2', 'C3']`, `avg_pairwise_sim=0.9077`
- `lambda=0.50`: `['C1', 'C4', 'C2']`, `avg_pairwise_sim=0.7394`
- `lambda=0.25`: `['C1', 'C4', 'C3']`, `avg_pairwise_sim=0.6689`
- `lambda=0.00`: `['C1', 'C4', 'C3']`, `avg_pairwise_sim=0.6689`

### Deduplication (`similarity_threshold=0.96`)
- Input: 5 chunks → Kept: `['D1', 'D4']` (distinct exception `D4` preserved!)
- Dropped: `1` duplicate chunk ID, `1` exact hash duplicate, `1` near-duplicate.

### Pipeline & API Checks
- Cross-encoder reranker reordered `B` from `original_rank=2` → `final_rank=1` with logit scores.
- Simulated HTTP `503` reranker outage returned Stage-1 hybrid order with `degraded=True`, `rerank_score=None`, and explicit `degraded_reason`.
- All 5 modes (`dense`, `hybrid`, `hybrid_rerank`, `hybrid_mmr`, `hybrid_rerank_mmr`), `/rag/advanced`, evaluator metrics, blank-input `400`, all **53** OpenAPI operations, and `jiter loaded: False` passed.
- **Limitation:** Live NVIDIA NIM reranking calls were not executed from the sandbox (outbound network disabled; `NVIDIA_RERANK_MODEL` and `NVIDIA_RERANK_URL` still hold placeholders in `ai_service/.env`). Configure them locally to call a supported NIM reranking model (e.g. `nvidia/nv-rerankqa-mistral-4b-v3`).
