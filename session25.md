# Session 25 — Agentic RAG with LangGraph

**Date:** 2027-01-02  
**Project Folder:** `d:\Gen AI\ai_service`

## Goal
Build an intelligent retrieval agent combining **LangGraph (`ToolNode`, `tools_condition`, `MessagesState`), LangChain `@tool` wrappers, bounded retrieval planning, centralized `EvidenceManager`, and HITL write handoff** — reusing all existing retrieval and business read implementations without duplication.

## Modules Created (`langgraph_service/agentic_rag/`)
- [schemas.py](file:///d:/Gen%20AI/ai_service/langgraph_service/agentic_rag/schemas.py) — Hard budgets (`MAX_AGENT_ITERATIONS=8`, `MAX_RETRIEVAL_ATTEMPTS=3`, `MAX_GENERATION_ATTEMPTS=2`, `MAX_TOOL_CALLS=10`, `MAX_SUBQUESTIONS=5`, `MAX_CONCURRENT_WORKERS=3`, `REQUEST_TIMEOUT_SECONDS=60`) and `PlanStep`, `RetrievalPlan`, `StrategyDecision`, `EvidenceItem`.
- [state.py](file:///d:/Gen%20AI/ai_service/langgraph_service/agentic_rag/state.py) — `AgenticRAGState(MessagesState)` with order-independent `merge_evidence()` reducer and `initial_turn_state()`.
- [prompts.py](file:///d:/Gen%20AI/ai_service/langgraph_service/agentic_rag/prompts.py) — Planner, retrieval agent, and factual synthesis prompts treating evidence strictly as untrusted data.
- [evidence_manager.py](file:///d:/Gen%20AI/ai_service/langgraph_service/agentic_rag/evidence_manager.py) — Provenance (`knowledge` vs. `business_api`), deduplication, authoritative filter (excludes HyDE/summaries), day-window contradiction detection, and context-budget formatting.
- [retrieval_tools.py](file:///d:/Gen%20AI/ai_service/langgraph_service/agentic_rag/retrieval_tools.py) — 8 read-only retrieval `@tool` wrappers (`semantic_search`, `keyword_search`, `bm25_search`, `hybrid_search`, `parent_document_search`, `sentence_window_search`, `multi_vector_search`, `reranked_search`) + 6 reused read-only business `@tool`s (zero write tools exposed).
- [router.py](file:///d:/Gen%20AI/ai_service/langgraph_service/agentic_rag/router.py) & [planner.py](file:///d:/Gen%20AI/ai_service/langgraph_service/agentic_rag/planner.py) — LLM strategy router + deterministic baseline, write-action detector (`is_write_action_request()`), and bounded structured planner.
- [nodes.py](file:///d:/Gen%20AI/ai_service/langgraph_service/agentic_rag/nodes.py) & [edges.py](file:///d:/Gen%20AI/ai_service/langgraph_service/agentic_rag/edges.py) — Safe tool invocation, untried correction strategy selector, and factual citation-checked synthesis.
- [adaptive_graph.py](file:///d:/Gen%20AI/ai_service/langgraph_service/agentic_rag/adaptive_graph.py), [corrective_graph.py](file:///d:/Gen%20AI/ai_service/langgraph_service/agentic_rag/corrective_graph.py), [self_rag_graph.py](file:///d:/Gen%20AI/ai_service/langgraph_service/agentic_rag/self_rag_graph.py) — Graph conversions of Adaptive, Corrective, and Self-RAG-inspired pipelines.
- [agentic_graph.py](file:///d:/Gen%20AI/ai_service/langgraph_service/agentic_rag/agentic_graph.py) — `ToolNode` + `tools_condition` retrieval agent AND complete bounded Agentic RAG workflow (short-circuits simple queries, runs bounded parallel plan steps, hands write requests off to HITL).
- [evaluator.py](file:///d:/Gen%20AI/ai_service/langgraph_service/agentic_rag/evaluator.py), [examples.py](file:///d:/Gen%20AI/ai_service/langgraph_service/agentic_rag/examples.py), & [__init__.py](file:///d:/Gen%20AI/ai_service/langgraph_service/agentic_rag/__init__.py) — 30-question labeled evaluation suite (`EVAL_QUESTIONS_30`), offline demos, and exports.

## New Endpoints (131 total OpenAPI operations)
- `POST /langgraph/rag/adaptive`, `/corrective`, `/self`, `/plan`, `/agent`, `/agentic`, `/stream` (SSE), `/compare`
- `GET /langgraph/rag/visualize/{graph_name}` (`adaptive`, `corrective`, `self_rag`, `agent`, `agentic`)

## Verification (`test_agentic_rag.py`, exit code `0`)
- 30-question routing baseline: **28/30 (`0.9333`)**.
- Bounded planner, evidence dedupe, non-authoritative filtering (`HYDE` dropped), and contradiction detection passed.
- Adaptive, Corrective (retry switched strategy & succeeded on attempt 2), Self-RAG-inspired, `ToolNode`+`tools_condition` agent, HITL write handoff (`status="needs_approval"`), full Agentic RAG, Mermaid output for all 5 graphs, and all 9 API endpoints (incl. SSE & `404`) passed.
- **131** OpenAPI ops total; `jiter loaded: False`.
- **Limitation:** Live NVIDIA NIM calls and browser Swagger testing were not performed from the sandbox.
