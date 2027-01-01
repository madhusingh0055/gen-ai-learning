# Session 22 — Advanced LangGraph Orchestration

**Date:** 2027-01-01  
**Project Folder:** `d:\Gen AI\ai_service`  
**LangGraph Version:** `1.3.6` (reusing existing dependencies).

## Goal
Extend `langgraph_service/` with production-oriented orchestration patterns: **cyclic loops, static & dynamic parallelism (`Send`), fan-out/fan-in with RRF, `Command` routing, reusable subgraphs with state mapping, MapReduce summarization, order-independent reducers, `RetryPolicy`, `GraphRecursionError`, and graceful fault tolerance**.

## Modules Created (`langgraph_service/advanced/`)
- [error_handling.py](file:///d:/Gen%20AI/ai_service/langgraph_service/advanced/error_handling.py) — `TransientServiceError`, `PermanentConfigError`, `make_error_record()`, and order-independent reducers: `merge_list`, `merge_dicts`, `merge_token_usage`, `merge_documents` (higher score wins + merged `retrievers` list + deterministic sort), `merge_by_worker_id`, `merge_errors`.
- [retry_policy.py](file:///d:/Gen%20AI/ai_service/langgraph_service/advanced/retry_policy.py) — `is_transient_error()` (retries network/timeout/429/5xx, never retries 401/403/`ValueError`/`PermanentConfigError`), `build_retry_policy()`, `demo_retry_policy_behavior()`, and isolated `build_nonterminating_graph()` / `demo_recursion_limit()` catching `GraphRecursionError`.
- [cyclic_graph.py](file:///d:/Gen%20AI/ai_service/langgraph_service/advanced/cyclic_graph.py) — Bounded `START → generate → evaluate → (accept | retry | stop)` loop (`max_iterations=3`, `recursion_limit=15`) reusing `grade_answer` / `grade_grounding`.
- [parallel_graph.py](file:///d:/Gen%20AI/ai_service/langgraph_service/advanced/parallel_graph.py) — Static parallel `START → [classify, sentiment, summarize] → combine → END` + `benchmark_sequential_vs_parallel()` (compile time excluded from timed `invoke()`).
- [fan_out_fan_in.py](file:///d:/Gen%20AI/ai_service/langgraph_service/advanced/fan_out_fan_in.py) — BM25 + Dense + Parent-Child fan-out → RRF fan-in preserving originating `retrievers`, setting `degraded=True` and recording structured errors when a branch fails.
- [dynamic_parallel.py](file:///d:/Gen%20AI/ai_service/langgraph_service/advanced/dynamic_parallel.py) — Dynamic `Send` workers for decomposed subquestions (handles empty lists, caps at `MAX_DYNAMIC_WORKERS=5`, preserves failed worker status in `worker_results`).
- [command_graph.py](file:///d:/Gen%20AI/ai_service/langgraph_service/advanced/command_graph.py) — `Command(update=..., goto=...)` with typed `Command[Literal[...]]` destinations (no static outgoing edges attached to avoid dual execution).
- [subgraphs.py](file:///d:/Gen%20AI/ai_service/langgraph_service/advanced/subgraphs.py) — 4 reusable read-only subgraphs (`billing`, `refund`, `technical`, `knowledge`), demonstrating different parent/child state schemas (`SubgraphSharedState` ↔ `RetrievalChildState`) via a wrapper node.
- [map_reduce.py](file:///d:/Gen%20AI/ai_service/langgraph_service/advanced/map_reduce.py) — MapReduce document summarization via `Send("map_chunk", ...)` (`MAX_MAP_CHUNKS=8`) with order-preserving `reduce` and `compare_sequential_vs_map_reduce()`.
- [support_workflow.py](file:///d:/Gen%20AI/ai_service/langgraph_service/advanced/support_workflow.py) — Integrated parent workflow: `normalize → [classify, sentiment, urgency] → Command → subgraph (RetryPolicy) → cyclic verify/refine → END` (`recursion_limit=20`).
- [examples.py](file:///d:/Gen%20AI/ai_service/langgraph_service/advanced/examples.py) & [__init__.py](file:///d:/Gen%20AI/ai_service/langgraph_service/advanced/__init__.py) — Offline demos and `get_advanced_mermaid()` across all 11 graphs/subgraphs.

## New Endpoints (98 total OpenAPI operations)
- `POST /langgraph/cyclic`
- `POST /langgraph/parallel`
- `POST /langgraph/fan-out`
- `POST /langgraph/dynamic`
- `POST /langgraph/command`
- `POST /langgraph/subgraph`
- `POST /langgraph/map-reduce`
- `POST /langgraph/support`
- `POST /langgraph/benchmark`
- `GET /langgraph/advanced/visualize/{graph_name}`

## Verification Results (`test_langgraph_advanced.py`, exit code `0`)
- **Reducers:** Order-independent `merge_documents(a, b) == merge_documents(b, a)` with merged `retrievers=["bm25", "dense"]`; `merge_token_usage` summed to `42`.
- **`RetryPolicy` & Recursion:** Transient error recovered in `3` attempts; permanent `401` error failed fast in `1` attempt; nonterminating loop stopped cleanly by `GraphRecursionError` at `recursion_limit=8`.
- **Cyclic:** Attempt 1 failed → feedback → Attempt 2 passed (`iterations=2`, `total_tokens=50`); max-iteration stop verified (`status="max_iterations_reached"`).
- **Static Parallel Benchmark** *(simulated `80ms` sleep per node, compile excluded)*: `seq=254.29ms`, `par=107.29ms`, **`speedup=2.37x`**. *(Earlier run with `30ms` sleep + compile included measured `139.8ms` vs `144.05ms`, illustrating why thread/compile overhead dominates tiny tasks!)*
- **Fan-out / Fan-in:** Simulated Qdrant outage degraded honestly (`degraded=True`, `errors=1`) while surviving `bm25` + `parent_child` fused cleanly with `retrievers=["bm25", "parent_child"]`.
- **Dynamic `Send`:** Empty list handled (`empty_subquestions`); 7 subquestions capped to `5` workers; failed `SQ03` worker preserved as `status="error"`.
- **`Command` & Subgraphs:** `Command` routed refund message to `refund`; all 4 subgraphs passed (including degraded read-only payment lookup); integrated parent workflow routed urgent refund `pay_004` to `refund_subgraph` with `urgency="high"`.
- **MapReduce Benchmark** *(7 chunks, simulated `60ms` sleep per chunk)*: `seq=431.45ms`, `mr=264.51ms`, **`speedup=1.63x`**.
- **Mermaid & API:** Verified Mermaid output for all **11** advanced graphs; all **10** new endpoints returned HTTP `200` (`404` on unknown graph); **98** OpenAPI ops total; `jiter loaded: False`.

## Limitations & Notes
- No checkpointing, persistent graph memory, or human-in-the-loop interrupts yet.
- Live NVIDIA NIM latency benchmarking and browser Swagger testing were not performed from the sandbox (outbound network disabled).
- Pre-existing duplicate FastAPI route definitions in `main.py` emit `Duplicate Operation ID` warnings (left untouched to keep this commit scoped).
