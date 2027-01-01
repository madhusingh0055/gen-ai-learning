# Session 13 — Complete RAG Pipeline from Scratch

**Date:** 2027-01-01  
**Project Folder:** `d:\Gen AI\ai_service`

## Goal
Build a complete **Retrieval-Augmented Generation (RAG)** pipeline from scratch in Python using NVIDIA NIM and Qdrant (no LangChain RAG abstractions, no hybrid search, no reranking, no agentic RAG), grounding answers in retrieved CloudDesk support documents with validated source citations.

## Changes Made (What, Why & Use)

### 1. [rag_service/prompts.py](file:///d:/Gen%20AI/ai_service/rag_service/prompts.py) *(new)*
- Added `RAG_SYSTEM_PROMPT` instructing the LLM to:
  - Answer strictly from supplied context
  - Cite document IDs as `[D001]`
  - Say explicitly when context is insufficient
  - Acknowledge conflicting retrieved documents
  - Treat retrieved text strictly as untrusted reference data (prompt-injection defense)
- Added `UNGROUNDED_SYSTEM_PROMPT` for `POST /rag/compare`.

### 2. [rag_service/retriever.py](file:///d:/Gen%20AI/ai_service/rag_service/retriever.py) *(new)*
- `retrieve_documents(query, top_k=5, score_threshold=None, category=None, backend="qdrant")`:
  - Uses Qdrant by default (`backend="qdrant"`), and allows explicit `backend="numpy"` (existing NumPy brute-force semantic search) for testing or environments where `cygrpc` is blocked.
  - Filters weak matches via `score_threshold` and warns that similarity scores are **not** probabilities or guarantees of relevance.

### 3. [rag_service/context_builder.py](file:///d:/Gen%20AI/ai_service/rag_service/context_builder.py) *(new)*
- `build_context(documents, max_chars=3000)` formats docs as `[Source: D001]\nTitle: ...\nContent: ...`.
- Stops cleanly at document boundaries when `max_chars` would be exceeded (never chopping policy text mid-sentence).
- Explains character-based limit (~4 English chars/token) vs. true tokenizer-based limits.

### 4. [rag_service/generator.py](file:///d:/Gen%20AI/ai_service/rag_service/generator.py) *(new)*
- `generate_answer(question, context)` reuses `llm.get_client()` (`jiter`-free `client.post`) with low `temperature=0.1` for factual answers, capturing `generation_time_ms`, `token_usage`, and `final_prompt`.
- `generate_ungrounded_answer(question)` runs normal generation without retrieved context for comparison.

### 5. [rag_service/pipeline.py](file:///d:/Gen%20AI/ai_service/rag_service/pipeline.py) *(new)*
- `extract_citations()` & `validate_citations()`: validates every cited `[D001]` ID against retrieved context and flags any `unsupported_citations` (e.g., `[D999]`), reminding that valid IDs alone don't guarantee factual faithfulness.
- `rag_pipeline(...)`: returns `insufficient_context=True` with a clear fallback reply whenever no docs pass retrieval/threshold—never fabricating an answer.
- `compare_normal_vs_rag(...)` powers `POST /rag/compare`.

### 6. [schemas.py](file:///d:/Gen%20AI/ai_service/schemas.py), [main.py](file:///d:/Gen%20AI/ai_service/main.py), [rag_service/examples.py](file:///d:/Gen%20AI/ai_service/rag_service/examples.py), [README.md](file:///d:/Gen%20AI/ai_service/README.md)
- Added 4 new endpoints (**34 total OpenAPI operations** preserved):
  - `POST /rag/chat`
  - `POST /rag/retrieve`
  - `POST /rag/compare`
  - `POST /rag/debug` (no API keys or private reasoning exposed)
- Added offline RAG context/citation demo and `--live-rag` experiment runner covering all 8 questions.

## Verification (Mock `/v1/embeddings` + `/v1/chat/completions`, `backend="numpy"`)
Ran `test_rag_pipeline.py`:
- Offline context builder & citation validation verified (`max_chars=220` cleanly included only `D001`; `[D001]` valid vs. `[D999]` flagged as unsupported).
- All 8 experiment questions verified: in-scope questions grounded with retrieved sources & token counts (`238`); out-of-scope questions (`cryptocurrency`, `president of France`) returned `insufficient_context=True` with `sources=[]` and `0` generation call.
- `top_k` values `1, 3, 5, 10` verified via `POST /rag/retrieve`.
- `POST /rag/compare` returned both ungrounded and RAG answers.
- `POST /rag/debug` returned bounded `context` (`<= 260` chars), `final_prompt` containing conflict & untrusted-data rules, and confirmed API key was never exposed.
- Blank messages returned `400`; all **34** OpenAPI operations registered; `jiter loaded: False`.
- **Limitations:** Default `backend="qdrant"` remains blocked on this Windows machine by `grpcio/cygrpc` Application Control (see [session12.md](file:///d:/Gen%20AI/session12.md)); live NVIDIA NIM calls and browser Swagger testing were not performed from the sandbox because outbound network access is disabled.

## Run Locally
```powershell
cd "d:\Gen AI\ai_service"
.\.venv\Scripts\Activate.ps1
python -m rag_service.examples              # offline demos (math, HNSW, context, citations)
python -m rag_service.examples --live-rag   # live RAG experiments
python -m uvicorn main:app --port 8001 --reload
```
Swagger UI: `http://127.0.0.1:8001/docs` → **RAG** section
