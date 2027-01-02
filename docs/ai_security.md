# AI Security & Guardrails — CloudDesk Threat Model & Guide

## 1. Threat Model

```mermaid
flowchart LR
    U["User / Uploads / Audio"] --> G["Input Guardrails & Auth"]
    R["RAG Docs / Vector Memory"] --> F["Trust Boundary Fence"]
    M["MCP Tool Results"] --> F
    A["A2A Remote Agents"] --> F
    G --> L["LLM Agent"]
    F --> L
    L --> TG["Tool Security Gateway (8 Checks)"]
    TG --> AP["Bound Human Approval (HITL)"]
    AP --> API["Business API (Independent Authz)"]
    L --> OG["Output Guardrails & Redaction"]
    TG --> AUD["Hash-Chained Audit Log"]
```

- **Protected assets:** Customer PII, payment/refund records, API keys/tokens, system prompts, HITL approval integrity.
- **Attackers:** Malicious end users, indirect prompt injectors via PDFs/screenshots/RAG docs, compromised remote MCP/A2A services, curious tenants probing cross-customer IDs.
- **Trust boundaries:** `trusted_system` → `trusted_service` → `authenticated_user` → `untrusted_external` (default-deny).
- **Attack paths & controls:**
  - *Direct/indirect prompt injection:* Fencing (`<UNTRUSTED_DATA>`), role-tag stripping, deterministic tool gating.
  - *Cross-customer access:* Never trust LLM-supplied `customer_id`; enforce ownership in `ToolSecurityGateway` **and** downstream backend APIs.
  - *Approval bypass/replay:* `ApprovalEngine` binds approval to `(approver, principal, operation, resource_id, exact arguments_hash, expiry, single-use consumed flag)`.
  - *Secret leakage:* `redact_text()` / `redact_dict()` scrub API keys, bearer tokens, card-like numbers, and emails.
  - *MCP tool poisoning & untrusted A2A:* Allowlists, description injection checks, URL allowlists, context minimization.
- **Residual risks:** Local in-memory rate limiting is single-process only; HS256 dev JWT fixture must be replaced with external OAuth 2.1/OIDC + HTTPS/mTLS in production; regex-based injection detection is a defense-in-depth signal, never the sole control.

## 2. Running Security Checks & Red-Team Suite

```powershell
& "d:\Gen AI\ai_service\.venv\Scripts\python.exe" -m security.red_team.reports
& "d:\Gen AI\ai_service\.venv\Scripts\python.exe" -m pytest "d:\Gen AI\security\tests" -v
```

## 3. Interview Questions
1. Why is a prompt-injection classifier never sufficient as the only defense?
2. Why must authorization be enforced at both the Tool Gateway and the underlying Business API?
3. How do you prevent approval replay or argument tampering in HITL workflows?
4. Why are Agent Cards and MCP tool descriptions treated as untrusted inputs?
5. Why is in-memory rate limiting inadequate for multi-instance production deployments?
