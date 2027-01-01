# Session 23 — LangGraph Persistence, Checkpointing & Memory

**Date:** 2027-01-01  
**Project Folder:** `d:\Gen AI\ai_service`  
**Packages Installed:** `langgraph-checkpoint-sqlite 3.2.0`, `aiosqlite 0.22.1`, `sqlite-vec 0.1.9`.

## Goal
Add thread-scoped short-term persistence (`InMemorySaver`, `SqliteSaver`, `AsyncSqliteSaver`), thread management, state inspection/modification, checkpoint history, replay, time-travel branching, durable failure recovery, idempotency fundamentals, and cross-thread long-term memory (`InMemoryStore`).

## Modules Created (`langgraph_service/persistence/`)
- [checkpointer.py](file:///d:/Gen%20AI/ai_service/langgraph_service/persistence/checkpointer.py) — Lifecycle helpers for `InMemorySaver`, `SqliteSaver` (`checkpoints.sqlite`, `check_same_thread=False`), `AsyncSqliteSaver`, and `delete_thread_checkpoints()`. Closed cleanly in FastAPI `lifespan`.
- [thread_manager.py](file:///d:/Gen%20AI/ai_service/langgraph_service/persistence/thread_manager.py) — Lightweight JSON thread registry (`threads.json`), UUID generation, regex `thread_id` validation, and per-thread `acquire_thread_lock()` concurrency serialization. *(Note: `thread_id` is NOT auth/authz.)*
- [memory_store.py](file:///d:/Gen%20AI/ai_service/langgraph_service/persistence/memory_store.py) — Shared `InMemoryStore` wrapper (`put`, `get`, `search`, `delete`, namespace `("customers", customer_id, category)`), blocks untrusted writes to `procedural_policy`, and documents all 5 memory types (working, short-term, semantic, episodic, procedural).
- [memory_graph.py](file:///d:/Gen%20AI/ai_service/langgraph_service/persistence/memory_graph.py) — `InMemorySaver` conversational graph + `trim_conversation_window()` (`trim_messages`) and `summarize_older_messages()`.
- [persistent_graph.py](file:///d:/Gen%20AI/ai_service/langgraph_service/persistence/persistent_graph.py) — `PersistentSupportState(MessagesState)` compiled with both SQLite checkpointer and `InMemoryStore`. Resets only request-specific fields per turn while preserving `messages`, `customer_id`, and `active_issue`. *(Declares `*, store: BaseStore` so LangGraph injects the compiled store cleanly.)*
- [state_manager.py](file:///d:/Gen%20AI/ai_service/langgraph_service/persistence/state_manager.py) — `sanitize_snapshot()`, `get_thread_state()`, and allowlisted `update_thread_state()` (only `customer_id`, `intent`, `active_issue`).
- [history.py](file:///d:/Gen%20AI/ai_service/langgraph_service/persistence/history.py) — `get_checkpoint_history()` wrapping `graph.get_state_history()`.
- [replay.py](file:///d:/Gen%20AI/ai_service/langgraph_service/persistence/replay.py) — Read-only `replay_from_checkpoint()` using `graph.invoke(None, config=selected.config)`.
- [time_travel.py](file:///d:/Gen%20AI/ai_service/langgraph_service/persistence/time_travel.py) — `branch_from_checkpoint()` forks an earlier checkpoint with a corrected intent while preserving original history.
- [durable_execution.py](file:///d:/Gen%20AI/ai_service/langgraph_service/persistence/durable_execution.py) — `run_recovery_demo()` (controlled failure before `generate` → seamless resume without re-running `classify`/`retrieve`/`fetch_customer`) + `demo_idempotency()` simulated ledger with SHA-256 idempotency keys.
- [examples.py](file:///d:/Gen%20AI/ai_service/langgraph_service/persistence/examples.py) & [__init__.py](file:///d:/Gen%20AI/ai_service/langgraph_service/persistence/__init__.py) — Offline runnable demos and exports.

## New Endpoints (111 total OpenAPI operations)
- `POST /langgraph/threads`
- `GET /langgraph/threads`
- `POST /langgraph/threads/{thread_id}/chat`
- `GET /langgraph/threads/{thread_id}/state`
- `GET /langgraph/threads/{thread_id}/history`
- `POST /langgraph/threads/{thread_id}/state`
- `POST /langgraph/threads/{thread_id}/replay`
- `POST /langgraph/threads/{thread_id}/branch`
- `DELETE /langgraph/threads/{thread_id}`
- `POST /langgraph/persistence/recovery-demo`
- `POST /langgraph/memory/{customer_id}`
- `GET /langgraph/memory/{customer_id}`
- `DELETE /langgraph/memory/{customer_id}/{key}`

## Verification Results (`test_langgraph_persistence.py`, exit code `0`)
- **`InMemorySaver`** continuity (`"Rahul"` remembered on thread 1, isolated from thread 2).
- **Message trimming & summarization** verified.
- **SQLite persistence across simulated restart:** closed DB connection, reset cached graph, reopened same `.sqlite` file, verified `"Rahul"` and `customer_id="C001"` survived.
- **`AsyncSqliteSaver`** async context manager verified.
- **State inspection, history, allowlisted update** (rejected non-allowlisted `messages`), **replay**, and **time-travel branching** (`history_preserved=True`) all passed.
- **Durable recovery:** failure injected at `generate`, resumed via `invoke(None, config)` with `steps_reexecuted=False`.
- **Idempotency:** retried operation returned `duplicate_skipped` with ledger count `1`.
- **Long-term `InMemoryStore`:** preferences shared across `mem-thread-a` and `mem-thread-b`, deletion verified, `procedural_policy` write blocked.
- **Invalid `thread_id`** (`../bad/path`) rejected.
- **Bug fixed during verification:** Changed `generate_reply` parameter from `*, store: BaseStore | None = None` to `*, store: BaseStore` so LangGraph `1.3.6` injects the compiled store automatically.
- All **13** new endpoints passed; **111** total OpenAPI ops; `jiter loaded: False`.

## Limitations & Notes
- `InMemoryStore` does not survive restarts (use synthetic data only; `thread_id` is not authentication).
- Live NVIDIA NIM calls and browser Swagger testing were not run from the sandbox.
- `**/langgraph_service/data/` added to `.gitignore` so runtime SQLite/JSON files are never committed.
