# Session 30 — Agent-to-Agent (A2A) Protocol

*(Git commit: Session 31)*

## Objective

Extend the CloudDesk AI Customer Support Platform with the official **Agent2Agent (A2A) Protocol** using **`a2a-sdk[http-server]` v1.4.1** (A2A v1.0 protobuf-backed types), enabling independent FastAPI agents (**Greeting**, **Billing**, **Refund**) to advertise Agent Cards, collaborate over JSON-RPC + streaming, persist tasks in SQLite, enforce inter-agent authentication/authorization, and delegate internally to existing **MCP tools** without introducing Docker, Redis, PostgreSQL, Kafka, or `uv`.

---

## Packages Installed & API Inspection

Added to [ai_service/requirements.txt](ai_service/requirements.txt) via `python -m pip`:
- `a2a-sdk[http-server]>=1.4.1,<2.0.0` (installed: `1.4.1`)

Key v1.0 SDK discoveries (verified before implementation):
- `AgentCard` uses `supported_interfaces=[AgentInterface(url=..., protocol_binding="JSONRPC", protocol_version="1.0")]` (served at `/.well-known/agent-card.json`).
- `Part(data=...)` expects a `google.protobuf.Value` (created via `a2a.helpers.new_data_part(...)`).
- `AgentExecutor.execute()` **must enqueue the initial `Task`** (`new_task_from_user_message(context.message)`) before emitting `TaskStatusUpdateEvent`.
- `TaskUpdater.cancel(message=...)` takes no `final=` kwarg in `1.4.1`.

---

## What Was Built

- **Common (`a2a_service/common/`):**
  - `config.py`: Localhost agent URLs (`8100` Greeting, `8101` Billing, `8102` Refund), `ALLOWED_AGENT_URLS`, timeouts, SQLite task DB path (`a2a_service/data/a2a_tasks.sqlite`, added to `.gitignore`).
  - `schemas.py`: Strict Pydantic artifacts (`BillingInvestigationArtifact`, `RefundEvaluationArtifact`, `PersistedA2ATask`).
  - `security.py`: Allowlist checks, local-dev Bearer JWT validation (`mint_a2a_dev_token`, `verify_a2a_bearer`), scope/cross-customer authorization (`enforce_customer_authz`), and FastAPI auth middleware keeping `/.well-known/agent-card.json` and `/health` readable.
  - `persistence.py`: `SQLiteTaskRepository` (durable local task storage keeping business JSON DB untouched).
  - `logging.py`: Structured A2A event logging with secret redaction.
- **Greeting Demo (`a2a_service/demos/hello_agent.py`):** Minimal standalone A2A server + official client discovery/message exchange.
- **Billing Agent (`a2a_service/billing/` — port `8101`):** Official Agent Card (`payment_investigation`, `long_running_billing_audit`), reuses `mcp_service.tools.payments` (private to the agent, no direct JSON reads), supports `input_required`, streaming status updates, cooperative cancellation, and validated `BillingInvestigationArtifact`.
- **Refund Agent (`a2a_service/refund/` — port `8102`):** Official Agent Card (`refund_eligibility`, `refund_status`), reuses `mcp_service.tools.refunds` + `policy://refunds`, never executes financial refunds (`requires_human_approval=True`, `executed_financial_refund=False`), produces `RefundEvaluationArtifact`.
- **Supervisor (`a2a_service/supervisor/`):**
  - `discovery.py`: Allowlisted `A2ACardResolver` + skill matching.
  - `a2a_client.py`: Official `create_client` wrapper supporting streaming, `get_task`, `cancel_task`, auth headers, and allowlist validation.
  - `orchestration.py`: Discovers Billing & Refund cards, delegates payment investigation, passes verified evidence to Refund Agent, checks for cross-customer mismatch, and synthesizes a grounded answer.
  - `api.py`: Convenience REST router (`/a2a-demo/{chat,agents,tasks/{task_id},tasks/{task_id}/cancel,health}`), also mounted in `ai_service/main.py`.
- **Demos (`a2a_service/demos/`):** `hello_agent.py`, `discovery_demo.py`, `task_demo.py`, `streaming_demo.py`, `cancellation_demo.py`.
- **Docs:** [docs/a2a_fundamentals.md](docs/a2a_fundamentals.md) and updated [ai_service/README.md](ai_service/README.md).

---

## Tests Executed & Actual Results

```powershell
& "d:\Gen AI\ai_service\.venv\Scripts\python.exe" -m pytest "d:\Gen AI\a2a_service\tests" -v
```

Result: **10 passed, 0 failed, 1 warning in 12.24s** (deprecation warning for legacy A2A SDK tracing).

Verified against live local `uvicorn` + `a2a-sdk 1.4.1` FastAPI servers:
- `test_agent_cards.py`: Official v1.0 Agent Cards & skill lookup.
- `test_discovery.py`: Hello World Greeting Agent discovery + message exchange + unlisted URL rejection.
- `test_tasks.py`: `input_required` state, completed duplicate-payment task with Pydantic `BillingInvestigationArtifact`, SQLite persistence across simulated restart, nonexistent task lookup.
- `test_streaming.py`: Live streaming `working` → `artifact_update` → `completed`, plus live cooperative `cancel_task` on a long-running read-only task.
- `test_security.py`: Bearer JWT validation/expiry, cross-customer `403`, missing scope `403`, allowlist check, live HTTP auth middleware (`/.well-known/agent-card.json` `200`, unauth RPC `401`, valid JWT `200`), agent unavailability, and audit secret redaction.
- `test_integration.py`: Full Supervisor → A2A → Billing Agent + Refund Agent → `/a2a-demo/*` end-to-end flow.

*(Note: Live `ai_service/main.py` import remains affected by the pre-existing Windows Application Control block on `ormsgpack` inside `langgraph`, so `/a2a-demo/*` was tested via `create_supervisor_app()` directly.)*
