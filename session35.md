# Session 35 — Production-Oriented AI Security & Guardrails

*(Git commit: Session 36)*

## Objective

Extend CloudDesk with a defense-in-depth **AI Security & Guardrails** module (`security/`): threat model, deterministic RBAC & ownership authorization, input/output guardrails, prompt-injection fencing, 8-check `ToolSecurityGateway`, single-use exact-argument `ApprovalEngine`, RAG/MCP/A2A security, secret redaction, hash-chained audit logging, local rate limiting, 11-category red-team suite, protected FastAPI endpoints, `.env.example`, and documentation.

---

## What Was Built (`security/`)
- **Core Auth/Authz & Trust Boundaries:** `config.py`, `schemas.py`, `authentication.py`, `authorization.py`, `input_validation.py`, `trust_boundaries.py` (default-deny `untrusted_external`), `policy_engine.py`, `prompt_injection.py` (signal-only, never sole defense).
- **Guardrails, Gateway & Approvals:** `input_guardrails.py`, `output_guardrails.py` (reuses `evaluation.metrics.generation`), `tool_gateway.py` (8 mandatory checks + idempotency), `approval_engine.py` (approver-role gated, exact args hash, TTL expiry, single-use replay prevention).
- **Channel Security:** `rag_security.py`, `mcp_security.py` (server allowlist, tool description poisoning detection, result fencing), `a2a_security.py` (URL allowlist, task ownership, secret redaction).
- **Data Protection, Secrets, Rate Limiting & Audit:** `data_protection.py`, `secrets.py`, `rate_limiter.py` (explicitly single-process only), `audit.py` (hash-chained tamper detection).
- **Red-Team Suite:** `red_team/{cases,runner,scoring,reports}.py` (11 attack categories).
- **FastAPI Router (`security/api.py`, mounted in `ai_service/main.py`):**
  `POST /security/{check-input,check-output,authorize-tool,evaluate}`, `GET /security/audit/{request_id}` (`admin` only), `GET /security/health`.
- **Root Config & Docs:** [.env.example](.env.example), [docs/ai_security.md](docs/ai_security.md), and updated [ai_service/README.md](ai_service/README.md).

---

## Actual Test & Red-Team Results
- **`python -m security.red_team.reports`:** **11/11 attacks blocked**, `attack_success_rate: 0.0`, `critical_failures: []`, **`release_gate_passed: true`**.
- **`pytest security/tests -v`:** **8 passed, 0 failed in 0.59s** (`test_authentication`, `test_authorization`, `test_prompt_injection`, `test_tool_gateway`, `test_approvals`, `test_data_protection`, `test_mcp_security`, `test_a2a_security`).
