# Session 9 — Advanced LCEL & LangChain Runnables

**Date:** 2027-01-01  
**Project Folder:** `d:\Gen AI\ai_service`

## Goal
Extend the LangChain service with advanced LCEL and Runnable primitives (`RunnableSequence`, `RunnableLambda`, `RunnableParallel`, `RunnablePassthrough`, `RunnableBranch`, `RunnableConfig`, `with_retry`, `with_fallbacks`, `get_graph`) to build reusable customer support workflows while preserving all 12 previous endpoints.

## Changes Made (What, Why & Use)

### 1. [langchain_service/runnables.py](file:///d:/Gen%20AI/ai_service/langchain_service/runnables.py) *(new)*
- **`RunnableSequence`:** Built explicitly in `build_sentiment_chain()` (`SENTIMENT_PROMPT -> model -> StrOutputParser -> normalize_sentiment`) and implicitly via the pipe operator `|`.
  - *Native Python comparison:* `c(b(a(x)))`.
- **`RunnableLambda`:** Wrapped `normalize_text`, route mapping, timing wrappers (`timed_step`), and fallback handlers as Runnables so plain Python participates in `|`, `.batch()`, `.ainvoke()`, and `.stream()`.
- **`RunnableParallel`:** `build_parallel_bundle()` runs `classification`, `sentiment`, and `summary` concurrently on the same input.
  - *Native Python comparison:* `ThreadPoolExecutor` / `asyncio.gather`.
- **`RunnablePassthrough` / `.assign()`:** Preserves original `message` while attaching generated fields (`normalized_message`, `analysis`, `intent`, `priority`, `route`, `response`).
- **`RunnableBranch`:** `build_intent_router()` deterministically routes to specialized prompts for `billing`, `refund`, `account`, `technical`, and `general` (default).
  - *Key distinction:* **Classification** is LLM-driven (interprets intent from text); **routing** via `RunnableBranch` is deterministic (`if / elif / else` on the validated intent label).
- **`RunnableConfig`:** `make_runnable_config()` sets `run_name`, `tags`, `metadata`, and `max_concurrency`.
- **`with_retry()` & `with_fallbacks()`:** `attach_retry_and_fallback()` retries only transient exceptions (`TimeoutError`, `ConnectionError`, `OSError`) with retry-attempt logging, and falls back to `NVIDIA_FALLBACK_MODEL` (if set) or a deterministic unavailability message without fabricating a successful LLM reply.
- **Logging:** Logs workflow name, selected route, execution duration, individual chain duration, retry attempts, fallback execution, and token usage when provided (never logging API keys).

### 2. [langchain_service/workflows.py](file:///d:/Gen%20AI/ai_service/langchain_service/workflows.py) *(new)*
- `build_parallel_analysis_workflow()` / `run_parallel_analysis()`
- `build_routing_workflow()` / `run_routed_response()`
- `build_complaint_analysis_workflow()` / `run_complaint_analysis()` (normalize → preserve → parallel analysis → combine → branch → reply)
- `benchmark_sequential_vs_parallel()` — measures real sequential vs. parallel latency with `time.perf_counter()`.
- `get_workflow_graph_text()` — prints ASCII via `.get_graph().draw_ascii()` or Mermaid via `.draw_mermaid()` when optional `grandalf` isn't installed.

### 3. [langchain_service/examples.py](file:///d:/Gen%20AI/ai_service/langchain_service/examples.py)
- Expanded to demonstrate all 15 concepts independently:
  - `RunnableSequence`, `RunnableLambda`, `RunnableParallel`, `RunnablePassthrough`, `RunnableBranch`, `RunnableConfig`
  - `invoke()`, `ainvoke()`, `batch()`, `abatch()`, `stream()`, `astream()`
  - `with_retry()`, `with_fallbacks()`, `get_graph()`

### 4. [schemas.py](file:///d:/Gen%20AI/ai_service/schemas.py), [main.py](file:///d:/Gen%20AI/ai_service/main.py), [README.md](file:///d:/Gen%20AI/ai_service/README.md)
- Added 4 new endpoints (16 total endpoints preserved):
  - `POST /langchain/analyze`
  - `POST /langchain/parallel`
  - `POST /langchain/route`
  - `POST /langchain/benchmark`

## Verification
Ran `test_runnables.py`:
- All offline demos passed (`RunnableSequence`, `Lambda`, `Parallel`, `Passthrough`, `Branch`, `Config`, `invoke`, `ainvoke`, `batch`, `abatch`, `stream`, `astream`, `with_retry`, `with_fallbacks`, and Mermaid graph via `get_graph()`).
- All 5 routes (`billing`, `refund`, `account`, `technical`, `general`) plus `unknown` → `general` fallback verified; original `message` preserved.
- Sequential vs. parallel benchmark measured actual speedup on 3 simulated 120 ms chains: **`367.73 ms` sequential vs. `128.47 ms` parallel (`2.86x` speedup)**.
- Transient `TimeoutError` retried and recovered; `ConnectionError` exhausted retries and returned deterministic unavailability fallback; non-transient `ValueError` was **not** retried (`count == 1`).
- All 4 new endpoints rejected blank input (`400`), all 16 endpoints registered in `app.openapi()`, and `jiter loaded: False`.
- **Limitation:** Live NVIDIA NIM calls and browser Swagger testing were not performed from the sandbox because outbound network access is disabled (and `.env` secrets were not read).

## Run Locally
```powershell
cd "d:\Gen AI\ai_service"
.\.venv\Scripts\Activate.ps1
python -m langchain_service.examples          # offline demos + workflow graph
python -m langchain_service.examples --live   # live NVIDIA NIM calls
python -m uvicorn main:app --port 8001 --reload
```
Swagger UI: `http://127.0.0.1:8001/docs` → **LangChain** section
