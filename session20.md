# Session 20 — Adaptive RAG, Corrective RAG & Self-RAG-Inspired Workflows

**Date:** 2027-01-01  
**Project Folder:** `d:\Gen AI\ai_service`

## Goal
Introduce **intelligent routing, LLM-as-a-Judge grading, feedback loops, and self-correction** in pure native Python with an explicit `RAGState` model — preparing the codebase for clean migration to LangGraph in the next session.

## Modules Created (`rag_service/intelligent_rag/`)
- [schemas.py](file:///d:/Gen%20AI/ai_service/rag_service/intelligent_rag/schemas.py) — Strict Pydantic (`extra="forbid"`) schemas: `RouteDecision`, `DocumentGrade`, `EvidenceGrade`, `GroundingGrade`, `AnswerGrade`, `SelfRAGDecision`.
- [state.py](file:///d:/Gen%20AI/ai_service/rag_service/intelligent_rag/state.py) — LangGraph-ready `RAGState` with observable `execution_trace`, duplicate-query & repeated-state fingerprint detection, and `BudgetTracker` (`max_llm_calls`, `max_tokens`, `timeout_seconds`).
- [prompts.py](file:///d:/Gen%20AI/ai_service/rag_service/intelligent_rag/prompts.py) — Dedicated judge/generation prompts treating retrieved docs strictly as **untrusted data**, `jiter`-free `call_raw_llm()`, and `call_structured_judge()` (JSON parse + Pydantic validation + single retry).
- [router.py](file:///d:/Gen%20AI/ai_service/rag_service/intelligent_rag/router.py) — `route_query()` (LLM structured routing to `direct_response`, `basic_rag`, `advanced_rag`, `business_api`, `clarification`, `out_of_scope`) + `deterministic_route_query()` baseline.
- [document_grader.py](file:///d:/Gen%20AI/ai_service/rag_service/intelligent_rag/document_grader.py) — `grade_document()`, `grade_documents_batch()` (bounded concurrency), `filter_relevant_documents()`, and `grade_evidence()` (covered, missing, contradictions, suggested query).
- [hallucination_grader.py](file:///d:/Gen%20AI/ai_service/rag_service/intelligent_rag/hallucination_grader.py) — Separate deterministic citation validator (`validate_citations_deterministic()`) + LLM claim-level grounding judge (`grade_grounding()`). Always overrides false-accept LLM judgments when cited IDs are invalid.
- [answer_grader.py](file:///d:/Gen%20AI/ai_service/rag_service/intelligent_rag/answer_grader.py) — `grade_answer()` evaluating relevance, completeness, clarity, and resolution independently of factual grounding.
- [adaptive_rag.py](file:///d:/Gen%20AI/ai_service/rag_service/intelligent_rag/adaptive_rag.py) — `AdaptiveRAG` dispatching queries to direct LLM, basic RAG, hybrid+decomposition advanced RAG, existing read-only `agent.run_agent`, clarification, or out-of-scope.
- [corrective_rag.py](file:///d:/Gen%20AI/ai_service/rag_service/intelligent_rag/corrective_rag.py) — `CorrectiveRAG` (CRAG-inspired, local KB only — no web search): retrieve → grade → drop irrelevant → grade evidence → rewrite / hybrid / parent-child retry within `max_retries` → grounded answer or abstain.
- [self_rag.py](file:///d:/Gen%20AI/ai_service/rag_service/intelligent_rag/self_rag.py) — `SelfRAG` (Self-RAG-inspired using explicit LLM grading instead of trained reflection tokens): decide retrieval → retrieve & grade → generate → verify grounding & answer quality → accept / regenerate / retrieve more / abstain.
- [evaluator.py](file:///d:/Gen%20AI/ai_service/rag_service/intelligent_rag/evaluator.py) & [examples.py](file:///d:/Gen%20AI/ai_service/rag_service/intelligent_rag/examples.py) — Manually labeled routing/grounding datasets, precision/recall/false-accept/false-reject metrics, loop guard demo, and architecture comparison matrix.

## New Endpoints (80 total OpenAPI operations)
- `POST /rag/route`
- `POST /rag/grade/documents`
- `POST /rag/grade/evidence`
- `POST /rag/grade/grounding`
- `POST /rag/grade/answer`
- `POST /rag/adaptive`
- `POST /rag/corrective`
- `POST /rag/self`
- `POST /rag/intelligent/compare`

## Key Concepts Learned
- **Adaptive vs. CRAG vs. Self-RAG:** Adaptive chooses the cheapest *strategy* up front; CRAG fixes *retrieval* failures before answering; Self-RAG adds reflection at both *retrieval and generation*.
- **Grounding vs. relevance:** Grounded ≠ complete, and relevant ≠ factually supported — both must be evaluated separately.
- **LLM-as-a-Judge limitations:** LLM graders can false-accept or false-reject; always pair with deterministic checks (citation ID allowlist) and human-labeled eval sets.
- **Loop safety:** Hard `BudgetTracker` caps, duplicate-query tracking, state fingerprints, and early stopping prevent runaway retries and token burn.

## Verification (`test_intelligent_rag.py`, exit code `0`)
- Offline demos passed: deterministic routing baseline (`accuracy=1.0` on 10 manually labeled cases after fixing `"Thank you for the help!"` regex in `router.py`), citation validator (`valid=['D001']`, `invalid=['D999']`), false-accept/false-reject metrics (`precision=0.5`, `recall=0.5`), and loop guard (`duplicate_allowed=False`).
- Structured output single-retry verified (recovered from invalid JSON on attempt 1).
- Adaptive RAG verified across all 6 routes (`direct_response`, `basic_rag`, `advanced_rag`, `business_api`, `clarification`, `out_of_scope`).
- Corrective RAG verified recovery (`D003` irrelevant → rewritten query → `D001` relevant → `corrected=True`, `retry_count=1`) and abstention (`status="abstained"`).
- Self-RAG verified regenerate → verify → accept loop (caught invalid `[D999]` / unsupported claim on turn 1, regenerated grounded `[D001]` on turn 2 → `status="completed_verified"`, `generation_retries=1`).
- Deterministic citation check verified overriding a mocked false-accept LLM judge (`grounded=False`, `invalid_citations=['D999']`).
- All **9** new endpoints returned HTTP `200`; **80** OpenAPI operations registered; `jiter loaded: False`.

## Limitations & Notes
- Live NVIDIA NIM API calls and browser Swagger testing were not performed from the sandbox (outbound network disabled). All workflow tests used deterministic mocked judges/retrievers.
- Pre-existing duplicate FastAPI route definitions in `main.py` from earlier sessions emit `Duplicate Operation ID` warnings (left untouched to keep this commit scoped).
