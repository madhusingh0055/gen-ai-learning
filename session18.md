# Session 18 — Query Transformation & Advanced RAG

**Date:** 2027-01-01  
**Project Folder:** `d:\Gen AI\ai_service`

## Goal
Implement all 6 query transformation techniques (**Query Rewriting, Multi-Query Retrieval, HyDE, Step-Back Prompting, Query Decomposition, and Conversational Query Contextualization**) independently and combined inside a unified `QueryTransformationPipeline` integrated with hybrid retrieval, RRF, optional cross-encoder reranking, and grounded RAG answer generation.

## Modules Created (`rag_service/query_transformation/`)
- [prompts.py](file:///d:/Gen%20AI/ai_service/rag_service/query_transformation/prompts.py) — Dedicated prompts, `MAX_QUERY_CHARS=1000`, `MAX_GENERATED_QUERIES=5`, `MAX_SUBQUESTIONS=5`, `LLM_TIMEOUT_SECONDS=25.0`, `call_transform_llm()` (`jiter`-free), `dedupe_queries()`, and `parse_json_list_field()`.
- [query_rewriter.py](file:///d:/Gen%20AI/ai_service/rag_service/query_transformation/query_rewriter.py) — `rewrite_query()` preserving error codes/IDs with original-query fallback.
- [multi_query.py](file:///d:/Gen%20AI/ai_service/rag_service/query_transformation/multi_query.py) — `generate_queries()` with Pydantic validation, deduplication, cap, and always keeping original query.
- [hyde.py](file:///d:/Gen%20AI/ai_service/rag_service/query_transformation/hyde.py) — `generate_hypothetical_document()` tagged `verified=False`, embedded with `input_type="passage"`, **never** injected as factual evidence in the final RAG prompt.
- [step_back.py](file:///d:/Gen%20AI/ai_service/rag_service/query_transformation/step_back.py) — `generate_step_back_query()` returning `[original, step_back]` so specific identifiers stay in the original path.
- [decomposition.py](file:///d:/Gen%20AI/ai_service/rag_service/query_transformation/decomposition.py) — `decompose_query()` with Pydantic validation and per-subquestion evidence tracking (`subquestion_coverage`).
- [contextualizer.py](file:///d:/Gen%20AI/ai_service/rag_service/query_transformation/contextualizer.py) — `contextualize_query()` reusing `memory.py` history to resolve follow-ups without inventing details.
- [pipeline.py](file:///d:/Gen%20AI/ai_service/rag_service/query_transformation/pipeline.py) — `QueryTransformationPipeline` supporting explicit selection of `original`, `rewrite`, `multi_query`, `hyde`, `step_back`, `decomposition`, `contextualize`, bounded concurrent retrieval (`ThreadPoolExecutor(max_workers=4)`), RRF fusion, optional reranking using the **original question**, and grounded RAG generation.
- [evaluator.py](file:///d:/Gen%20AI/ai_service/rag_service/query_transformation/evaluator.py) & [examples.py](file:///d:/Gen%20AI/ai_service/rag_service/query_transformation/examples.py) — Identifier preservation (query drift check), subquestion coverage rate, and offline demos + cost table.

## New Endpoints (62 total OpenAPI operations preserved)
- `POST /query/rewrite`
- `POST /query/multi`
- `POST /query/hyde`
- `POST /query/step-back`
- `POST /query/decompose`
- `POST /query/contextualize`
- `POST /search/transformed`
- `POST /rag/transformed`
- `POST /query/compare`

## Verification (`test_query_transform.py`)
- Offline demos passed: deduplication (`limit=3`), JSON list parsing, identifier preservation (`1.0` good vs. `0.0` drifted when `PAY-103` dropped), subquestion coverage (`0.6667`), and cost table.
- All 6 individual endpoints passed (`rewrite` kept `PAY-102`, `multi` generated 3 + original = 4, `hyde` flagged `verified=False`, `step_back` returned 2 queries, `decompose` returned 3 subquestions, `contextualize` resolved `"it"` → `Pro` using real `memory.py` history).
- **HyDE safety verified:** Confirmed `HYDE_UNIQUE_MARKER` appeared in retrieval only and **never** entered the final RAG `Knowledge context:` prompt.
- `decomposition` returned `subquestion_coverage` for all 3 subquestions; `POST /query/compare` returned all requested strategies.
- All **62** OpenAPI operations registered; `jiter loaded: False`.
- **Limitation:** Live NVIDIA NIM transformation calls and browser Swagger testing were not performed from the sandbox (outbound network disabled).
