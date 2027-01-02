# Session 26 — Advanced Agent Architectures

**Date:** 2027-01-02  
**Project Folder:** `d:\Gen AI\ai_service`

## Goal
Implement and compare 10 autonomous agent architectures (**ReAct, Plan-and-Execute, Replanning, Reflection, Reflexion-inspired, Evaluator-Optimizer, LLM Compiler-inspired, Tree of Thoughts-inspired, Autonomous Task Agent, and Architecture Router**) using LangGraph, LangChain, shared budgets, DAG validation, episodic memory, and HITL write handoffs.

## Modules Created (`langgraph_service/agent_architectures/`)
- [schemas.py](file:///d:/Gen%20AI/ai_service/langgraph_service/agent_architectures/schemas.py) — Pydantic models (`PlanTask`, `ExecutionPlan`, `CritiqueResult`, `EpisodicLesson`, `CandidateHypothesis`, `ArchitectureRouteDecision`) + default limits (`MAX_AGENT_ITERATIONS=10`, `MAX_LLM_CALLS=15`, `MAX_TOOL_CALLS=12`, `MAX_PLAN_TASKS=8`, `MAX_REPLANS=3`, `MAX_REFLECTIONS=3`, `MAX_TREE_NODES=10`, `MAX_CONCURRENT_TASKS=3`, `MAX_EXECUTION_SECONDS=90`).
- [budget_manager.py](file:///d:/Gen%20AI/ai_service/langgraph_service/agent_architectures/budget_manager.py) — Thread-safe global `BudgetManager` shared across nested workflows.
- [state.py](file:///d:/Gen%20AI/ai_service/langgraph_service/agent_architectures/state.py) & [prompts.py](file:///d:/Gen%20AI/ai_service/langgraph_service/agent_architectures/prompts.py) — Reusable `AgentArchitectureState(MessagesState)` and observable-action prompts.
- [task_manager.py](file:///d:/Gen%20AI/ai_service/langgraph_service/agent_architectures/task_manager.py) — DAG validation, read-only tool allowlist enforcement, Kahn's topological sort + cycle detection, `compute_ready_tasks()`, and `propagate_blocked_tasks()`.
- [react_agent.py](file:///d:/Gen%20AI/ai_service/langgraph_service/agent_architectures/react_agent.py) — `ToolNode` + `tools_condition` ReAct loop with duplicate-call guard and max iterations.
- [plan_execute.py](file:///d:/Gen%20AI/ai_service/langgraph_service/agent_architectures/plan_execute.py) — Structured Plan-and-Execute with DAG validation and upstream failure propagation.
- [replanner.py](file:///d:/Gen%20AI/ai_service/langgraph_service/agent_architectures/replanner.py) — Dynamic replanning (max 3 replans, duplicate-plan signatures, skips obsolete tasks when an existing refund is found).
- [reflection_agent.py](file:///d:/Gen%20AI/ai_service/langgraph_service/agent_architectures/reflection_agent.py) — Generate → Critique → Revise → Accept loop stopping early on `needs_more_evidence`.
- [reflexion_agent.py](file:///d:/Gen%20AI/ai_service/langgraph_service/agent_architectures/reflexion_agent.py) — Reflexion-inspired episodic memory (`InMemoryStore`), no weight fine-tuning, rejects prompt-injected policy-override lessons.
- [evaluator_optimizer.py](file:///d:/Gen%20AI/ai_service/langgraph_service/agent_architectures/evaluator_optimizer.py) — Separate generator & evaluator paired with deterministic citation validation.
- [llm_compiler.py](file:///d:/Gen%20AI/ai_service/langgraph_service/agent_architectures/llm_compiler.py) — Dependency-aware parallel wave scheduler (`ThreadPoolExecutor`) with upstream failure propagation.
- [tree_of_thoughts.py](file:///d:/Gen%20AI/ai_service/langgraph_service/agent_architectures/tree_of_thoughts.py) — Bounded beam-search hypothesis exploration (`branching_factor`, `max_depth`, `beam_width`, `max_nodes`, branch pruning).
- [autonomous_agent.py](file:///d:/Gen%20AI/ai_service/langgraph_service/agent_architectures/autonomous_agent.py) — Goal-oriented priority task queue with duplicate-task guard, budgets, and HITL `pending_approvals` handoff.
- [architecture_router.py](file:///d:/Gen%20AI/ai_service/langgraph_service/agent_architectures/architecture_router.py), [evaluator.py](file:///d:/Gen%20AI/ai_service/langgraph_service/agent_architectures/evaluator.py), [examples.py](file:///d:/Gen%20AI/ai_service/langgraph_service/agent_architectures/examples.py), & [__init__.py](file:///d:/Gen%20AI/ai_service/langgraph_service/agent_architectures/__init__.py).

## New Endpoints (144 total OpenAPI operations)
- `POST /agents/react`, `/plan-execute`, `/replan`, `/reflection`, `/reflexion`, `/evaluator-optimizer`, `/compiler`, `/tree-search`, `/autonomous`, `/route`, `/execute`, `/compare`
- `GET /agents/visualize/{architecture}` (`react`, `plan_execute`, `reflection`)

## Verification (`test_agent_architectures.py`, exit code `0`)
- Architecture router eval: **10/10 (`1.0`)** after ordering `reflection` before short-pronoun `clarification`.
- DAG validation rejected unauthorized tool (`delete_customer`), missing dependency (`T99`), and cyclic dependency (`T1↔T2`).
- ReAct loop & duplicate-call stop verified.
- Plan-and-Execute & dependency failure propagation verified.
- Replanning detected existing refund → skipped `T2`, added `T3_REF_STATUS`.
- Reflection accepted `v2` & stopped early on `needs_more_evidence`.
- Reflexion reused validated episodic lesson (`run 1: 2 attempts` → `run 2: 1 attempt`) and rejected prompt-injected lesson.
- Evaluator-Optimizer accepted valid draft and blocked invalid citation `[D999]` despite permissive evaluator.
- LLM Compiler executed `[['T1', 'T2'], ['T3', 'T4'], ['T5']]` in `237.58ms` (`40ms` simulated delay/task).
- Tree of Thoughts pruned `['H3', 'H4']` and selected `H2.1`.
- Autonomous agent blocked duplicate follow-up and handed write task to HITL (`status="needs_approval"`).
- All **13** `/agents/*` endpoints passed; **144** OpenAPI ops total; `jiter loaded: False`.
- **Limitation:** Live NVIDIA NIM API calls and browser Swagger testing were not performed from the sandbox.
