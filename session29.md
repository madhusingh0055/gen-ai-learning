# Session 29 — Advanced Model Context Protocol (MCP) Features

*(Git commit: Session 30)*

## Objective

Extend the CloudDesk AI Customer Support Platform with production-oriented MCP capabilities using the official Python MCP SDK (`FastMCP` v1.30.0), `langchain-mcp-adapters` v0.3.2, FastAPI, LangGraph, Pydantic, HTTPX, and `pytest` — staying local with the existing JSON database and `pip` (no `uv`, Docker, Redis, PostgreSQL, or Kafka).

---

## Verified SDK Capabilities (`mcp 1.30.0`)

Before implementation, installed APIs were inspected directly:
- `FastMCP(..., token_verifier=..., auth=AuthSettings(...), structured_output=True)`
- `Context`: `elicit`, `elicit_url`, `report_progress`, `read_resource`, `session`, `request_id`
- `ClientSession`: `sampling_callback`, `elicitation_callback`, `list_roots_callback`, `message_handler`, `call_tool(..., progress_callback=...)`
- `ServerSession`: `create_message`, `list_roots`, `send_tool_list_changed`, `send_resource_list_changed`, `send_prompt_list_changed`
- `mcp.server.auth.provider.{TokenVerifier, AccessToken}` and `AuthSettings`
- `pyjwt` installed; `opentelemetry.api` installed (`opentelemetry.sdk` not installed → console/in-memory OpenTelemetry-compatible tracing used with zero extra infrastructure)

---

## Milestones & Changes Implemented

1. **Split MCP Servers (`mcp_service/servers/`)**:
   - `customer_server.py`: `get_customer_details`, `get_customer_tickets`, `investigate_customer_account`, `investigate_payment_with_elicitation`
   - `billing_server.py`: `get_payment_history`, `get_payment_details`, `get_customer_refunds`, `get_refund_details`, `create_refund` (simulated approval-required only — never mutates backend data)
   - `knowledge_server.py`: `search_knowledge`, `retrieve_policy`, `search_troubleshooting_docs`, `read_support_doc`, `summarize_article_via_sampling`, `trigger_resource_list_changed_demo`, resources `policy://refunds` & `policy://subscriptions`
   - All 3 servers support `--transport stdio|streamable-http`, localhost-only HTTP binding, and optional `--require-auth`.

2. **Multi-Server Client (`mcp_service/clients/multi_server_client.py`)**:
   - Explicit config for `customer`, `billing`, and `knowledge` using `MultiServerMCPClient` with `tool_name_prefix=True`, collision detection (`detect_tool_collisions`), schema inspection, timeout/error isolation, and per-agent allowlists.

3. **Structured Outputs (`mcp_service/advanced/structured_outputs.py`)**:
   - Pydantic models (`CustomerRecord`, `TicketRecord`, `PaymentRecord`, `RefundRecord`, `KnowledgeHit`, `PolicyDocument`, `CreateRefundSimulationResult`, `InvestigationSummary`, `StructuredToolEnvelope`) with `structured_output=True` and text fallback compatibility.

4. **Tool Authorization & Security (`mcp_service/security/`)**:
   - `token_validation.py`: Local-dev HS256 JWT fixture (ephemeral secret unless set via env — explicitly NOT production OAuth 2.1), validating signature, `iss`, `aud`, `exp`, `sub`, `scope`, `customer_id`.
   - `authentication.py`: `LocalDevTokenVerifier`, `build_auth_settings()`, RFC 9728-style `build_protected_resource_metadata()`, `extract_principal_from_header()`, `make_local_stdio_principal()`.
   - `tool_permissions.py`: `TOOL_PERMISSIONS` (`create_refund` → `["refund:write"]`), `SERVER_ALLOWED_TOOLS`, `AGENT_SERVER_ALLOWLISTS`.
   - `authorization.py`: Trusted-principal scope & customer ownership checks (never trusting LLM-supplied `customer_id`), SSRF loopback guard, canonical path traversal guard, prompt-injection detection/tagging, and output size cap.

5. **Elicitation, Sampling, Roots, Progress, Cancellation & Notifications (`mcp_service/advanced/`, `clients/`)**:
   - `elicitation.py` + `clients/elicitation_client.py`: Official `ctx.elicit()` with `PaymentIdentifierForm`, secret-field rejection guard, capability detection, `accept`/`decline`/`cancel` handling.
   - `sampling.py` + `clients/sampling_client.py`: Official `ctx.session.create_message()` with consent gate, timeout, token/cost cap, capability check, and optional host-side `ChatNVIDIA` adapter (never silently substituted inside the server).
   - `roots.py` + `docs/customer_support/{duplicate_charge_guide,err_401_troubleshooting}.md`: Client-declared `roots/list` plus independent `Path.resolve()` boundary check.
   - `progress.py` + `cancellation.py`: 5-stage read-only `investigate_customer_account` emitting `ctx.report_progress` only when supported, with cooperative `CancellationToken` returning safe partial results.
   - `notifications.py`: Official `send_tool_list_changed`, `send_resource_list_changed`, `send_prompt_list_changed`.

6. **MCP Gateway & Observability (`mcp_service/gateway/`, `mcp_service/observability/`)**:
   - `registry.py`, `policy.py`, `routing.py` (rejects duplicate/ambiguous names with `409`), `app.py` (`MCPGateway` orchestrating auth, routing, authorization, timeout, output cap, tracing, metrics, and sanitized audit logs).
   - `tracing.py`, `metrics.py`, `audit.py`: Redacts `token`, `authorization`, `password`, `secret`, `api_key`.

7. **LangGraph Supervisor Workflow (`mcp_service/langgraph_mcp_workflow.py`)**:
   - Routes `billing_agent` → Billing server, `account_agent` → Customer server, `knowledge_agent` → Knowledge server, `verification_agent` → evidence check, `supervisor` → grounded synthesis, all through `MCPGateway`.

8. **FastAPI Demo Endpoints (`ai_service/main.py`, `ai_service/schemas.py`, `ai_service/README.md`)**:
   - `GET /mcp-advanced/servers`, `GET /mcp-advanced/tools`, `POST /mcp-advanced/invoke` (auth), `POST /mcp-advanced/chat` (auth), `POST /mcp-advanced/investigate` (auth), `GET /mcp-advanced/traces/{request_id}` (auth), `GET /mcp-advanced/health`.

9. **Documentation**:
   - Created [docs/advanced_mcp.md](docs/advanced_mcp.md) covering all 16 concepts × 7 required sections (definition, why it exists, example, implementation, testing, common mistakes, interview questions).

---

## Tests Executed & Actual Results

### 1. Security, Elicitation & Sampling Suite

```powershell
& "d:\Gen AI\ai_service\.venv\Scripts\python.exe" -m pytest "d:\Gen AI\mcp_service\tests\test_security.py" "d:\Gen AI\mcp_service\tests\test_elicitation.py" "d:\Gen AI\mcp_service\tests\test_sampling.py" -v
```

Result: **23 passed, 0 failed** in `57.05s`.
- All 15 security scenarios verified (missing/expired/invalid/wrong-aud/wrong-iss tokens, insufficient scope, cross-customer access, prompt injection, malicious resource content, path traversal, SSRF loopback vs external/metadata URLs, argument manipulation, duplicate tool collision `409`, timeout `504`, oversized output cap, unapproved write `403`, elicitation secret-field rejection).
- Real STDIO official SDK **elicitation** (`accept`, `decline`, `cancel`, `unsupported`) and **roots** (`duplicate_charge_guide.md` allowed, `../../.env` blocked) verified.
- Real STDIO official SDK **sampling** (`createMessage` success, `consent_required`, `unsupported`, `cost_limit_exceeded`) verified.

### 2. Multi-Server, Auth HTTP, Progress, Cancellation, Notifications & Gateway Suite

```powershell
& "d:\Gen AI\ai_service\.venv\Scripts\python.exe" -m pytest "d:\Gen AI\mcp_service\tests\test_multi_server.py" "d:\Gen AI\mcp_service\tests\test_gateway.py" -v
```

Result: **6 passed, 3 skipped, 0 failed** in `11.89s`.
- **PASSED:**
  - `test_split_server_registrations`
  - `test_collision_detection_and_structured_payment_model`
  - `test_authenticated_streamable_http_billing_server` (live localhost HTTP server with `--require-auth`: `401` missing token, `401` wrong audience, `200` valid scoped token + `structuredContent` verified on `create_refund` simulation)
  - `test_progress_reporting_and_cancellation` (5-stage progress + partial result after stage 2 cancellation)
  - `test_official_notification_over_stdio` (`notifications/resources/list_changed` received via `ClientSession` `message_handler`)
  - `test_gateway_orchestration_and_audit_redaction`
- **SKIPPED (honest environment block):**
  - `test_multi_server_client_discovers_all_three_and_handles_bad_server`
  - `test_gateway_langgraph_supervisor_and_observability`
  - `test_fastapi_mcp_advanced_endpoints_auth_and_no_jiter`
  - **Reason:** Windows Application Control policy blocked `ormsgpack` (`ImportError: DLL load failed while importing ormsgpack: An Application Control policy has blocked this file`), which is imported internally by `langgraph` and `langchain_mcp_adapters`.

### 3. Static Compile Check
`py_compile.compile(...)` passed cleanly on `ai_service/main.py`, `ai_service/schemas.py`, `mcp_service/langgraph_mcp_workflow.py`, and `mcp_service/clients/multi_server_client.py`.

---

## Limitations & Environment Notes

- **Windows Application Control block on `ormsgpack`:** Newly triggered in this environment, preventing direct runtime import of `langgraph`, `langchain_mcp_adapters`, and `ai_service/main.py` during this test run. No OS policy bypass was attempted; tests that do not depend on `ormsgpack` ran and passed cleanly (29/29 non-blocked tests passed), and the 3 dependent tests skipped transparently with the exact `ImportError` reason.
- **Live NVIDIA NIM** was not executed in this offline run; sampling tests used a deterministic fake client generator.
- **Local-dev authentication fixture:** HS256 JWT helper is strictly for local testing/demonstration. Production deployments must use HTTPS/TLS and an external OAuth 2.1 Authorization Server.
