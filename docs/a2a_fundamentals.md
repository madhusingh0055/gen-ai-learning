# Agent-to-Agent (A2A) Protocol Fundamentals — CloudDesk Learning Guide

This guide explains how **Agent2Agent (A2A)** works in CloudDesk using the official **`a2a-sdk` v1.4.1** (A2A v1.0 protobuf-backed types, FastAPI integration, `A2ACardResolver`, `ClientFactory` / `create_client`, `DefaultRequestHandler`, and `TaskUpdater`).

---

## 1. MCP vs. A2A

| Aspect | MCP | A2A |
|---|---|---|
| Relationship | Agent → Tool / Resource / Prompt | Independent Agent → Independent Agent |
| Interface | Tool JSON schemas, URI resources | Agent Cards, Messages, Tasks, Artifacts |
| Execution | Usually short, focused operations | Supports long-running, streaming, multi-turn tasks |
| CloudDesk role | Billing/Refund agents read `backend/` via MCP | Supervisor delegates work to Billing (`8101`) & Refund (`8102`) |

**LangGraph orchestrates workflows · A2A connects independent agents · MCP connects agents to external tools and data.**

---

## 2. Agent Cards & Discovery

An **Agent Card** describes an agent's identity, URL binding, protocol version, capabilities, and skills. In A2A v1.0 (`a2a-sdk 1.4.1`), it is served at **`/.well-known/agent-card.json`** using `create_agent_card_routes(card)` and contains:
- `name`, `description`, `version`
- `supported_interfaces`: list of `AgentInterface(url=..., protocol_binding="JSONRPC", protocol_version="1.0")`
- `capabilities`: `streaming`, `push_notifications`
- `default_input_modes`, `default_output_modes`
- `skills`: `AgentSkill(id, name, description, tags, examples)`

**Security rule:** Agent Cards describe *claimed capabilities* — they are **not** proof of identity or authorization. Always restrict discovery to an explicit allowlist (`ALLOWED_AGENT_URLS` in `a2a_service/common/config.py`).

---

## 3. Messages vs. Parts vs. Tasks vs. Artifacts

- **Message** (`a2a.types.Message`, distinct from LangChain `HumanMessage`/`AIMessage`): One communication turn with `message_id`, `role` (`ROLE_USER` / `ROLE_AGENT`), optional `context_id` / `task_id`, and `parts`.
- **Parts** (`a2a.types.Part`): `text`, `data` (protobuf `Value` via `new_data_part()`), `raw`, or `url`.
- **Task** (`a2a.types.Task`): Stateful unit of work tracked across states:
  - `TASK_STATE_SUBMITTED` → `TASK_STATE_WORKING` → `TASK_STATE_COMPLETED`
  - Also: `TASK_STATE_INPUT_REQUIRED`, `TASK_STATE_FAILED`, `TASK_STATE_CANCELED`, `TASK_STATE_REJECTED`, `TASK_STATE_AUTH_REQUIRED`
- **Artifact** (`a2a.types.Artifact`): Validated structured output produced by a task (`BillingInvestigationArtifact`, `RefundEvaluationArtifact`).

---

## 4. Local CloudDesk Topology

| Service | Port | Key Endpoints |
|---|---|---|
| Business Backend | `8000` | REST `/customers`, `/payments`, `/refunds`, `/tickets` (JSON DB) |
| Billing A2A Agent | `8101` | `/.well-known/agent-card.json`, JSON-RPC `/` (uses Billing MCP internally) |
| Refund A2A Agent | `8102` | `/.well-known/agent-card.json`, JSON-RPC `/` (uses Refund MCP + `policy://refunds`) |
| Greeting Demo Agent | `8100` | `/.well-known/agent-card.json`, JSON-RPC `/` |
| Supervisor Demo API | `8001` | Convenience REST `/a2a-demo/{chat,agents,tasks/{id},tasks/{id}/cancel,health}` |

---

## 5. Task Persistence, Streaming, Cancellation & Input-Required

- **Persistence** (`a2a_service/common/persistence.py`): Stores task metadata and artifacts in local SQLite (`a2a_service/data/a2a_tasks.sqlite`), leaving the business JSON database untouched. Production multi-instance setups require a shared transactional database instead of a single local SQLite file.
- **Streaming**: Official `client.send_message(req)` yields `StreamResponse` events (`task`, `status_update`, `artifact_update`, `message`).
- **Cancellation**: `client.cancel_task(CancelTaskRequest(id=...))` triggers `AgentExecutor.cancel()`, sets the cooperative `asyncio.Event`, and marks read-only work `canceled`. Cancellation **never** rolls back already committed business mutations.
- **Input-Required**: When a user asks `"Investigate my payment."` without a `customer_id`, Billing Agent emits `TASK_STATE_INPUT_REQUIRED` via `updater.requires_input(...)`.

---

## 6. Authentication & Authorization

`a2a_service/common/security.py`:
- Leaves `/.well-known/agent-card.json` and `/health` readable for discovery.
- Protects JSON-RPC A2A endpoints with Bearer JWT validation (`verify_a2a_bearer` — local dev fixture only!).
- Validates `ALLOWED_AGENT_URLS` before every outbound call.
- Never trusts a `customer_id` merely because another agent supplied it (`enforce_customer_authz`).
- Production deployments require HTTPS/TLS, external OAuth 2.1 / OIDC / mTLS service-to-service auth, and tamper-evident audit logging.

---

## 7. Executable Examples

Start the Billing and Refund agents in separate terminals:

```powershell
& "d:\Gen AI\ai_service\.venv\Scripts\python.exe" -m a2a_service.billing.server
& "d:\Gen AI\ai_service\.venv\Scripts\python.exe" -m a2a_service.refund.server
```

Run demos:

```powershell
& "d:\Gen AI\ai_service\.venv\Scripts\python.exe" -m a2a_service.demos.discovery_demo
& "d:\Gen AI\ai_service\.venv\Scripts\python.exe" -m a2a_service.demos.task_demo
& "d:\Gen AI\ai_service\.venv\Scripts\python.exe" -m a2a_service.demos.streaming_demo
& "d:\Gen AI\ai_service\.venv\Scripts\python.exe" -m a2a_service.demos.cancellation_demo
```

---

## 8. Common Debugging Issues

| Symptom | Cause | Fix |
|---|---|---|
| `AgentCard` validation error | Using pre-1.0 `url=` field instead of `supported_interfaces=` | Use `AgentInterface(url=..., protocol_binding="JSONRPC", protocol_version="1.0")` |
| `Part(data=...)` type error | Passing raw dict instead of `google.protobuf.Value` | Use `a2a.helpers.new_data_part(dict_value)` |
| `401` calling Billing/Refund A2A | Missing or wrong-audience Bearer token | Mint/pass token with matching `aud=A2A_AUDIENCE` |
| `ValueError: not in allowlist` | Outbound URL not registered | Add trusted local URL to `ALLOWED_AGENT_URLS` |

---

## 9. Interview Questions

1. **What is A2A?** A standardized protocol for independent AI agents to discover capabilities and collaborate via messages, tasks, and artifacts.
2. **How do A2A and MCP complement each other?** MCP connects an agent to tools/resources; A2A connects independent agents to each other.
3. **Is an Agent Card proof of identity?** No — it only advertises claimed capabilities; always authenticate requests separately.
4. **Difference between a message, task, and artifact?** Message = communication turn; Task = stateful unit of work; Artifact = produced structured output.
5. **Can A2A agents use different LLMs or frameworks?** Yes — only the A2A wire interface is shared.
6. **When should you avoid A2A?** When simple in-process delegation (e.g. a local LangGraph subgraph or tool call) is sufficient.
