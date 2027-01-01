# Session 24 — Human-in-the-Loop (HITL) with LangGraph

**Date:** 2027-01-01  
**Project Folders:** `d:\Gen AI\ai_service` & `d:\Gen AI\backend`

## Goal
Enable CloudDesk to **propose** controlled business write operations while enforcing **deterministic authorization, dynamic `interrupt()` / `Command(resume=...)` pause-and-resume, argument editing with approval invalidation, clarification, escalation, audit logging, and atomic backend idempotency**.

## Backend Updates (`d:\Gen AI\backend\`)
- [database.py](file:///d:/Gen%20AI/backend/database.py) — Added `compute_request_hash()` and `find_record_by_idempotency_key()`.
- [schemas.py](file:///d:/Gen%20AI/backend/schemas.py) — Added optional `idempotency_key`, `request_hash`, and `operation_keys` fields to `Refund` and `Ticket`.
- [refunds.py](file:///d:/Gen%20AI/backend/routers/refunds.py) & [tickets.py](file:///d:/Gen%20AI/backend/routers/tickets.py) — Optional `Idempotency-Key` header persisted in the **same single atomic JSON write** as the mutation (prevents drift between data and operation records). Duplicate key + same payload returns original record; reused key + different payload returns HTTP `409 Conflict`. Added `GET /refunds/by-operation/{idempotency_key}` and `GET /tickets/by-operation/{idempotency_key}` for timeout reconciliation.

## AI Service Modules Created (`langgraph_service/human_in_loop/`)
- [schemas.py](file:///d:/Gen%20AI/ai_service/langgraph_service/human_in_loop/schemas.py) — `ActionProposal`, `HumanDecision`, and strict Pydantic arg schemas for all 4 write tools.
- [action_policy.py](file:///d:/Gen%20AI/ai_service/langgraph_service/human_in_loop/action_policy.py) — Deterministic policy classifying `read_only`, `low_risk_write`, `sensitive`, `restricted`, and `unknown`. All writes require approval; restricted/unknown tools are unconditionally denied (LLM cannot override).
- [idempotency.py](file:///d:/Gen%20AI/ai_service/langgraph_service/human_in_loop/idempotency.py) — Canonical SHA-256 argument hash & deterministic `action_id-V{version}` idempotency key.
- [audit.py](file:///d:/Gen%20AI/ai_service/langgraph_service/human_in_loop/audit.py) — Append-oriented local JSON audit trail (`audit_log.json`, not tamper-proof — demo only).
- [write_tools.py](file:///d:/Gen%20AI/ai_service/langgraph_service/human_in_loop/write_tools.py) — HTTPX write tools (`create_refund`, `create_support_ticket`, `update_ticket_status`, `update_refund_status`) with `Idempotency-Key` header and timeout reconciliation.
- [approval_manager.py](file:///d:/Gen%20AI/ai_service/langgraph_service/human_in_loop/approval_manager.py) — Persistent JSON approval store (`approvals.json`) tracking `pending`, `approved`, `rejected`, `expired`, `superseded`, `executing`, `executed`, `failed`, `reconciliation_required`.
- [argument_editor.py](file:///d:/Gen%20AI/ai_service/langgraph_service/human_in_loop/argument_editor.py) — Validates edited args, bumps `proposal_version`, recomputes `argument_hash`, marks prior version `superseded`, and requires fresh approval.
- [clarification.py](file:///d:/Gen%20AI/ai_service/langgraph_service/human_in_loop/clarification.py) — Missing-field clarification interrupt payload & validator (explicitly `authorizes_write: False`).
- [escalation.py](file:///d:/Gen%20AI/ai_service/langgraph_service/human_in_loop/escalation.py) — Local JSON escalation queue (`escalations.json`, `human_reviewed=False`).
- [interrupts.py](file:///d:/Gen%20AI/ai_service/langgraph_service/human_in_loop/interrupts.py) — Basic `interrupt()`, node-restart demo (`before_interrupt=2, after_interrupt=1`), static `interrupt_before` breakpoint, and sequential multi-interrupt workflow.
- [approval_graph.py](file:///d:/Gen%20AI/ai_service/langgraph_service/human_in_loop/approval_graph.py) — Full HITL graph separating proposal, deterministic policy, `clarify`, `approval` (`interrupt()`), `apply_edit`, and dedicated safe `execute_action` node (verifies existence, TTL, version, hash, status, policy before executing).
- [support_workflow.py](file:///d:/Gen%20AI/ai_service/langgraph_service/human_in_loop/support_workflow.py), [examples.py](file:///d:/Gen%20AI/ai_service/langgraph_service/human_in_loop/examples.py), & [__init__.py](file:///d:/Gen%20AI/ai_service/langgraph_service/human_in_loop/__init__.py) — API facade, Mermaid export, offline demos, and LangChain `HumanInTheLoopMiddleware` comparison.

## New Endpoints (122 total OpenAPI operations)
- `POST /langgraph/hitl/chat`
- `GET /langgraph/approvals`
- `GET /langgraph/approvals/{action_id}`
- `POST /langgraph/approvals/{action_id}/approve`
- `POST /langgraph/approvals/{action_id}/reject`
- `POST /langgraph/approvals/{action_id}/edit`
- `POST /langgraph/approvals/{action_id}/escalate`
- `POST /langgraph/threads/{thread_id}/resume`
- `GET /langgraph/escalations`
- `GET /langgraph/audit/{thread_id}`
- `GET /langgraph/hitl/visualize`

## Verification Results (`test_hitl.py`, exit code `0`)
- **Backend atomic idempotency** (isolated temp copy subprocess): `POST /tickets` with `Idempotency-Key` deduped retries (`t1.id == t2.id`), rejected tampered reuse (`409`), reconciled via `GET /tickets/by-operation/{key}` (`200`), and returned `404` for unknown refund key.
- **Interrupt behavior:** basic interrupt, node restart (`before_interrupt=2, after_interrupt=1`), static `interrupt_before` breakpoint, and sequential multi-interrupt passed.
- **Deterministic policy:** read-only auto, writes require approval, restricted & unknown denied.
- **Approval lifecycle:** paused with zero writes before approval; edit bumped `v1 → v2` with new hash & invalidated `v1`; survived simulated FastAPI restart; `v2` approved & executed with key `ACT-*-V2`.
- **Rejection, clarification→approval, prompt-injection restricted denial, escalation (`human_reviewed=False`), expired approval, audit trail, and `HumanInTheLoopMiddleware`** all passed.
- All **11** new HITL endpoints passed; **122** OpenAPI ops total; `jiter loaded: False`.

## Limitations & Notes
- Local development only: production requires authenticated reviewers, RBAC, and tamper-evident audit storage.
- Synthetic customer data only; live NVIDIA NIM calls and browser Swagger testing were not performed from the sandbox.
- Pre-existing duplicate FastAPI route definitions in `main.py` emit `Duplicate Operation ID` warnings (left untouched to keep this commit scoped).
