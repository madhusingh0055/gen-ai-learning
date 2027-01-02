# Context Engineering — CloudDesk Learning Guide

This guide explains the **Context Engineering** architecture implemented in `context_engineering/` (preserving all existing MCP, A2A, RAG, and LangGraph services with zero extra infrastructure).

---

## 1. Context Windows & Model Profiles
- Different NVIDIA NIM models have different context windows. Never fabricate unknown limits.
- `load_model_profile()` in `context_engineering/config.py` requires explicit `max_context_tokens` / `max_output_tokens` for unknown models.

## 2. Token Counting
- Characters and whitespace words are **not** exact token counts because subword tokenizers split punctuation, JSON syntax, and IDs (`PAY-102`).
- `count_tokens()` supports: **provider** counter → verified **tokenizer** → **conservative estimation** fallback (`is_estimated=True`).

## 3. Token Budgets & Priority Truncation
- Illustrative allocation (`DEFAULT_CONTEXT_BUDGET`): `system=1500`, `conversation=3000`, `retrieval=5000`, `tools=2000`, `memory=1500`, `output_reserve=2000`, `safety_margin=1000`.
- `enforce_priority_budget()` validates that total allocation fits the model limit, **never truncates `system_trusted` security instructions**, and raises `ContextOverflowError` if mandatory context cannot fit.

## 4. Dynamic Context Assembly & Ranking
- `ContextAssembler` separates `trusted_system_blocks` / `trusted_developer_blocks` from `untrusted_data_blocks` (wrapped in `[UNTRUSTED_DATA]` fences).
- `rank_context_items()` scores deterministically by relevance, recency, source reliability, priority, and token efficiency — never overriding trust or authorization.

## 5. Sliding Window & Tool-Call Integrity
- Supports last-N messages, last-N turns, and token-budget trimming (`sliding_window.py`).
- Groups `assistant(tool_calls)` atomically with following matching `tool` messages so orphaned `ToolMessage`s are never sent.

## 6. Summarization & Compaction
- `summarize_conversation()` produces a versioned `StructuredConversationSummary` separating **confirmed facts** (from tool outputs) from **unverified claims** (user assertions) and tracking `approval_status`, `evidence_refs`, and provenance.
- `compact_agent_context()` offloads oversized tool outputs to SQLite (`ContextOffloadStore`), summarizes older turns, and preserves authoritative `task_state` / checkpoints / pending approvals verbatim.

## 7. Semantic Memory
- `SemanticMemoryStore` distinguishes **conversation**, **episodic**, **semantic**, and **procedural** memories with deduplication, TTL expiry, strict `customer_id` isolation, and `untrusted_data=True`.

## 8. Tool-Output & Retrieval Optimization
- `optimize_tool_output()` removes noise (`internal_metadata`, `debug_information`, `unused_fields`) while preserving authorization/evidence keys — **never** use compressed output as the authoritative source for financial or approval decisions.
- `optimize_retrieved_docs()` compares `naive`, `reranked` (deduplicated + MMR diversity), and `compressed` modes while preserving citations.

## 9. Prompt Caching & Context Offloading
- `build_cache_friendly_layout()` orders blocks from most-stable prefix (`system`, `tools`, `stable_context`) to most-dynamic suffix (`conversation`, `user_request`), without claiming provider cache hits when unsupported/unverified.
- `SafeReadOnlyCache` scopes keys by `customer_id` so one user's response is never served to another.
- `ContextOffloadStore` stores large payloads in SQLite outside the prompt and enforces `customer_id` authorization on every retrieval (never exposing filesystem paths).

## 10. Multi-Agent Isolation & Security
- `plan_context_for_agent()` + `build_isolated_agent_context()` give Billing, Refund, and Technical agents only task-relevant context instead of sharing full histories.
- `build_a2a_handoff_context()` omits credentials, system prompts, and full private histories across A2A boundaries.
- `sanitize_context_item()` blocks cross-customer leakage, strips spoofed `<system>` tags, flags prompt-injection markers, and refuses to promote untrusted data to trusted instruction roles.

## 11. Runnable Examples

```powershell
& "d:\Gen AI\ai_service\.venv\Scripts\python.exe" -m context_engineering.examples
& "d:\Gen AI\ai_service\.venv\Scripts\python.exe" -m pytest "d:\Gen AI\context_engineering\tests" -v
```

## 12. Interview Questions
1. Why are character counts unsafe for LLM context budgeting?
2. Why must `assistant(tool_calls)` and `ToolMessage` be kept atomic during sliding-window trimming?
3. Why should a derived LLM summary never overwrite authoritative workflow/approval state?
4. What is the difference between provider prompt caching and application-level caching?
5. Why should retrieved RAG docs, memory, MCP outputs, and A2A messages always be fenced as untrusted data?
6. When does isolated multi-agent context outperform shared full-conversation context?
