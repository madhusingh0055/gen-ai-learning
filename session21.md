# Session 21 — LangGraph Fundamentals

**Date:** 2027-01-01  
**Project Folder:** `d:\Gen AI\ai_service`  
**Installed Package:** `langgraph 1.3.6` (already satisfied inside `.venv`; added `langgraph>=1.0.0` to `requirements.txt`).

## Goal
Learn LangGraph from scratch by building stateful graph-based workflows (`StateGraph`, nodes, normal & conditional edges, reducers, `MessagesState`, execution/streaming modes, and Mermaid visualization) and converting Basic RAG into a sequential LangGraph pipeline.

## Modules Created (`langgraph_service/`)
- [state.py](file:///d:/Gen%20AI/ai_service/langgraph_service/state.py) — State schemas using `TypedDict`, `Pydantic BaseModel`, `dataclass`, `Annotated`, `MessagesState`, plus input/output schema examples (`SupportInputState`, `SupportOutputState`), `BasicState`, `SupportState`, `RAGGraphState`, and `ChatState`.
- [reducers.py](file:///d:/Gen%20AI/ai_service/langgraph_service/reducers.py) — Replacement vs. accumulation (`operator.add`), counter reducer (`add_counts`), dict merge (`merge_dicts`), duplicate-aware list merge (`add_unique`), `add_messages` (ID replace + append), and a runnable parallel-conflict demo raising `InvalidUpdateError` when no reducer is attached.
- [edges.py](file:///d:/Gen%20AI/ai_service/langgraph_service/edges.py) — `INTENT_ROUTE_MAP`, `route_intent()`, and `should_fetch_customer()`.
- [nodes.py](file:///d:/Gen%20AI/ai_service/langgraph_service/nodes.py) — Reusable nodes returning partial state updates: `normalize_input`, `async_normalize_input`, `classify_intent` (reuses `classifier.py`), `retrieve_documents_node`, `fetch_customer_details_node` (read-only), `generate_response`, `validate_response`, and `make_specialized_support_node()`.
- [basic_graph.py](file:///d:/Gen%20AI/ai_service/langgraph_service/basic_graph.py) — Minimal non-LLM graph (`START → process → END`) with line-by-line comments + `MessagesState` chatbot graph (`ChatNVIDIA`).
- [support_graph.py](file:///d:/Gen%20AI/ai_service/langgraph_service/support_graph.py) — Sequential workflow (`START → normalize → classify → generate → validate → END`).
- [conditional_graph.py](file:///d:/Gen%20AI/ai_service/langgraph_service/conditional_graph.py) — Intent-based conditional routing (`billing`, `refund`, `technical`, `account`, `general`, `unknown` → `clarification_support`).
- [rag_graph.py](file:///d:/Gen%20AI/ai_service/langgraph_service/rag_graph.py) — Sequential LangGraph conversion of Basic RAG (`retrieve → build_context → generate → validate_citations`) + `compare_native_vs_langgraph_rag()`.
- [visualization.py](file:///d:/Gen%20AI/ai_service/langgraph_service/visualization.py) — Mermaid diagram generator via `graph.get_graph().draw_mermaid()` (no external renderer); saved 5 `.mmd` files in `langgraph_service/diagrams/` (`basic`, `sequential`, `conditional`, `support`, `rag`).
- [examples.py](file:///d:/Gen%20AI/ai_service/langgraph_service/examples.py) — Offline executable examples for reducers, parallel conflicts, `add_messages`, `invoke`/`ainvoke`/`batch`/`abatch`/`stream`/`astream`, and Mermaid output.
- [__init__.py](file:///d:/Gen%20AI/ai_service/langgraph_service/__init__.py) — Package exports.

## New Endpoints (88 total OpenAPI operations)
- `POST /langgraph/basic`
- `POST /langgraph/chat`
- `POST /langgraph/sequential`
- `POST /langgraph/conditional`
- `POST /langgraph/rag`
- `POST /langgraph/stream` (FastAPI `StreamingResponse` SSE `text/event-stream`, handles client disconnect & errors)
- `GET /langgraph/visualize/{graph_name}` (returns Mermaid source; HTTP `404` for unknown graph)
- `POST /langgraph/compare` (native Python RAG vs. LangGraph RAG)

## Verification (`test_langgraph.py`, exit code `0`)
- `PydanticSupportState` and `DataclassSupportState` initialized cleanly.
- Reducers verified: replacement (`["from_b"]`), list accumulation (`["from_a", "from_b"]`), counter (`3`), dict merge (`{"step_a": True, "step_b": True}`), unique list (`["billing", "urgent", "refund"]`), parallel collision raised `InvalidUpdateError`, `add_messages` replaced matching ID `msg-1` and appended `msg-2`.
- Basic (`"hello world"` → `"HELLO WORLD"`), `MessagesState` chat (mocked `ChatNVIDIA`), sequential (`["normalize", "classify", "generate", "validate"]`), and all 6 conditional routes (`billing_support`, `refund_support`, `technical_support`, `account_support`, `general_support`, `clarification_support`) passed.
- Execution modes `invoke`, `ainvoke`, `batch`, `abatch`, `stream` (`updates`, `values`), and `astream` passed.
- Sequential LangGraph RAG passed with mocked retriever/generator (`citations=["D001"]`).
- Saved **5** Mermaid `.mmd` files locally (`basic`, `sequential`, `conditional`, `support`, `rag`).
- All **8** new endpoints passed (including SSE streaming and `404` for unknown visualization name); **88** total OpenAPI operations; `jiter loaded: False`.

## Limitations & Notes
- Checkpointing, persistent cross-request graph memory, human-in-the-loop interrupts, and autonomous retry loops are intentionally excluded in this session (fundamentals only).
- Live NVIDIA NIM API calls and browser Swagger testing were not run from the sandbox (outbound network disabled).
- Pre-existing duplicate FastAPI route definitions in `main.py` emit `Duplicate Operation ID` warnings (left untouched to keep this commit scoped).
