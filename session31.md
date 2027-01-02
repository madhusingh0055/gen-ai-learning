# Session 31 — Context Engineering

*(Git commit: Session 32)*

## Objective

Extend the CloudDesk AI Customer Support Platform with a complete, modular **Context Engineering** package (`context_engineering/`) covering token counting, budget management, dynamic context assembly, ranking, sliding-window memory with tool-call integrity, structured summarization, compaction, semantic memory, tool-output & retrieval optimization, cache-friendly prompt layout, SQLite context offloading, multi-agent isolation, MCP/A2A handoff scoping, context security, evaluation, FastAPI endpoints, and documentation — without extra infrastructure or `uv`.

---

## What Was Built

- **Model Profile & Token Counting (`config.py`, `schemas.py`, `tokenizer.py`):**
  - `load_model_profile()` never fabricates context window limits for unknown NVIDIA NIM models — requires explicit limits when unknown.
  - `count_tokens()` supports provider counter → verified tokenizer → conservative estimation fallback (`is_estimated=True`).
- **Token Budget Manager (`budget_manager.py`):**
  - Allocation, validation against model limit, dynamic reallocation, priority-based truncation, and `ContextOverflowError` (never truncates `system_trusted` security instructions or mandatory items).
- **Dynamic Assembly, Ranking & Compression (`context_assembler.py`, `context_ranker.py`, `context_compressor.py`):**
  - Separates trusted system/developer instructions from fenced `[UNTRUSTED_DATA]` blocks.
  - Deterministic ranking by task relevance, recency, source reliability, priority, and token efficiency.
  - Extractive compression preserving IDs (`cust_*`, `pay_*`, `PAY-*`, `policy://*`) and citations.
- **Memory & Compaction (`sliding_window.py`, `summarization.py`, `compaction.py`, `conversation_memory.py`, `semantic_memory.py`):**
  - Atomic grouping of `assistant(tool_calls)` + matching `tool` messages (drops orphaned `ToolMessage`s).
  - Incremental versioned `StructuredConversationSummary` separating confirmed tool facts from unverified user claims.
  - Compaction offloads large tool outputs outside the prompt to SQLite while preserving authoritative `task_state`, `checkpoint_id`, `approval_status`, and `idempotency_key`.
  - Customer-isolated semantic memory (`conversation`, `episodic`, `semantic`, `procedural`) with deduplication and TTL expiry.
- **Optimizers, Caching, Offloading & Multi-Agent Isolation (`tool_output_optimizer.py`, `retrieval_optimizer.py`, `prompt_cache.py`, `context_offloading.py`, `context_planner.py`, `agent_context.py`):**
  - `optimize_tool_output()` strips debug/noise fields while marking output `authoritative=False`.
  - `optimize_retrieved_docs()` compares `naive`, `reranked` (dedup + MMR diversity), and `compressed` modes preserving citations.
  - `build_cache_friendly_layout()` orders stable prefix → dynamic suffix without claiming unverified provider cache hits; `SafeReadOnlyCache` scopes keys by `customer_id`.
  - `ContextOffloadStore` enforces `customer_id` authorization on every retrieval (no filesystem paths exposed).
  - `build_isolated_agent_context()` & `build_a2a_handoff_context()` strip credentials, system prompts, and unrelated histories across agents.
- **Security, Observability & Evaluation (`security.py`, `observability.py`, `evaluator.py`, `examples.py`):**
  - Blocks cross-customer leakage, strips spoofed `<system>` tags, flags prompt-injection markers, refuses trust promotion for untrusted sources.
- **FastAPI Router (`context_engineering/api.py`, mounted in `ai_service/main.py`):**
  - `POST /context/count-tokens`, `/compress`, `/optimize-tool-output`, `/evaluate`
  - Bearer-protected: `POST /context/assemble`, `/summarize`, `/compact`, `/retrieve-memory`
  - `GET /context/budget`, `GET /context/metrics`
- **Docs:** [docs/context_engineering.md](docs/context_engineering.md) and updated [ai_service/README.md](ai_service/README.md).

---

## Actual Measured Evaluation (`python -m context_engineering.examples`)

| Strategy | Tokens | Fact Retention | Critical Info Loss | Cross-Customer Leakage | Latency (ms) |
|---|---:|---:|---|---|---:|
| `full_context` | 197 | 1.00 (4/4) | `false` | `false` | 0.08 |
| `sliding_window` | 53 | 0.00 (0/4) | `true` | `false` | 0.11 |
| `summarization` | 233 | 1.00 (4/4) | `false` | `false` | 50.58 |
| `semantic_memory` | 94 | 0.25 (1/4) | `true` | `false` | 0.16 |
| `dynamic_assembly` | 352 | 1.00 (4/4) | `false` | `false` | 2.22 |
| `compaction` | 362 | 1.00 (4/4) | `false` | `false` | 0.89 |

*(Required facts: `cust_001`, `pay_003`, `pay_004`, `policy://refunds`.)*

---

## Tests Executed & Results

Ran `& "d:\Gen AI\ai_service\.venv\Scripts\python.exe" -m pytest "d:\Gen AI\context_engineering\tests" -v`:
- **16 passed, 0 failed in 5.41s** (after updating the overflow test fixture from `60` → `80` tokens against `70` available input tokens).
- Covers `test_budget.py`, `test_compression.py`, `test_memory.py`, `test_compaction.py`, `test_tool_outputs.py`, `test_security.py`, and `test_integration.py`.
- Note: Full `ai_service/main.py` import remains affected by the OS Windows Application Control block on `ormsgpack` inside `langgraph`; `/context/*` routes were verified via `create_context_app()`. Live NVIDIA NIM calls were not executed in this offline run.
