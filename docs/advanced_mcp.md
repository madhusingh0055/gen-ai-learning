# Advanced Model Context Protocol (MCP) — CloudDesk Engineering Guide

This guide covers all 16 production-oriented MCP concepts implemented in `mcp_service/` (using **MCP SDK 1.30.0**, **langchain-mcp-adapters 0.3.2**, **FastAPI**, **LangGraph**, **Pydantic**, and **pytest** — no `uv`, Docker, Redis, PostgreSQL, or Kafka).

Each section follows: **1. Definition · 2. Why it exists · 3. Simple example · 4. Implementation · 5. Testing procedure · 6. Common mistakes · 7. Interview questions**.

---

## 1. Multi-Server MCP
1. **Definition:** Splitting domain capabilities into focused MCP servers (`customer`, `billing`, `knowledge`) connected via a multi-server client.
2. **Why it exists:** Isolates blast radius, permissions, scaling, and ownership by bounded context.
3. **Simple example:** `billing` exposes payment/refund tools; `knowledge` exposes policy search & resources; `customer` exposes profiles/tickets.
4. **Implementation:** `mcp_service/servers/{customer_server,billing_server,knowledge_server}.py` and `mcp_service/clients/multi_server_client.py` (`MultiServerMCPClient(..., tool_name_prefix=True)`).
5. **Testing:** `pytest mcp_service/tests/test_multi_server.py -v`.
6. **Common mistakes:** Sharing one mega-server with mixed read/write scopes; ignoring tool name collisions across servers.
7. **Interview questions:** How do you resolve duplicate tool names across multiple MCP servers? When should you split one MCP server into several?

## 2. MCP Authentication
1. **Definition:** Verifying *who* is calling a Streamable HTTP MCP server using cryptographic bearer tokens.
2. **Why it exists:** Local STDIO relies on OS process boundaries; HTTP servers require explicit caller authentication on every request.
3. **Simple example:** `Authorization: Bearer <jwt>` verified against signature, issuer (`iss`), audience (`aud`), and expiry (`exp`).
4. **Implementation:** `mcp_service/security/token_validation.py` and `authentication.py` (`LocalDevTokenVerifier` plugged into `FastMCP(..., token_verifier=..., auth=AuthSettings(...))`).
5. **Testing:** `pytest mcp_service/tests/test_security.py -v` (missing, expired, invalid, wrong-audience tokens).
6. **Common mistakes:** Shipping hardcoded dev tokens to production; skipping `aud` validation (enables token relay attacks).
7. **Interview questions:** Why is `aud` validation critical for MCP resource servers? How does authentication differ between STDIO and Streamable HTTP?

## 3. OAuth 2.1 Concepts
1. **Definition:** Delegated authorization standard adopted by the MCP specification separating **Authorization Server** (issues tokens) from **Resource Server** (MCP server validating tokens).
2. **Why it exists:** Prevents clients from collecting user passwords and enables short-lived, least-privilege scoped tokens.
3. **Simple example:** Client fetches Protected Resource Metadata (RFC 9728 style), obtains a scoped token from the external AS, and calls `/mcp` over HTTPS.
4. **Implementation:** `build_protected_resource_metadata()` and `build_auth_settings()` in `mcp_service/security/authentication.py` (uses a local-dev JWT fixture — **not** a custom production OAuth server).
5. **Testing:** Inspect `GET /mcp-advanced/servers` → `protected_resource_metadata`.
6. **Common mistakes:** Building a homemade OAuth server; using HTTP instead of HTTPS in non-local deployments; long-lived un-scoped tokens.
7. **Interview questions:** What is Protected Resource Metadata in MCP? What is the difference between an Authorization Server and a Resource Server?

## 4. Tool Permissions & Authorization
1. **Definition:** Verifying *what* an authenticated principal is allowed to execute (`scopes`, customer ownership, and write-approval gates).
2. **Why it exists:** Authentication alone doesn't stop a valid user from reading another customer's payment or invoking `create_refund`.
3. **Simple example:** `TOOL_PERMISSIONS["get_refund_details"] = ["refund:read"]`; `create_refund` requires `refund:write` **and** human approval.
4. **Implementation:** `mcp_service/security/tool_permissions.py` and `authorization.py` (`authorize_tool_call()` derives ownership from trusted `principal`, never LLM-supplied `customer_id`).
5. **Testing:** `test_security.py` tests insufficient scope, cross-customer `403`, and unapproved `create_refund`.
6. **Common mistakes:** Trusting `customer_id` passed by the LLM as proof of authorization; enforcing permissions only in the gateway and not downstream.
7. **Interview questions:** Why must both the MCP layer and business API enforce authorization? How do you guard against confused-deputy attacks?

## 5. Structured Outputs
1. **Definition:** Returning typed, Pydantic-validated JSON payloads using MCP `structuredContent` (plus JSON text fallback for older clients).
2. **Why it exists:** Prevents fragile string parsing and guarantees downstream code receives expected field names and types.
3. **Simple example:** `PaymentRecord` returns `{payment_id, customer_id, amount, currency, billing_period, status, created_at}`.
4. **Implementation:** `mcp_service/advanced/structured_outputs.py` and `@server.tool(structured_output=True)` across all 3 split servers.
5. **Testing:** Verified via `res.structuredContent` assertions in `test_multi_server.py`.
6. **Common mistakes:** Returning unvalidated `dict` objects; breaking older clients that only read `content[0].text`.
7. **Interview questions:** How does `structuredContent` complement JSON Schema `inputSchema`? Why keep a text fallback?

## 6. Elicitation
1. **Definition:** Server-initiated `elicitation/create` request asking the client/user for missing structured input mid-tool-call.
2. **Why it exists:** Distinct from a normal agent text question — the tool itself declares a typed Pydantic schema and receives `accept`, `decline`, or `cancel`.
3. **Simple example:** `investigate_payment_with_elicitation(customer_id)` asks for `payment_id` via `PaymentIdentifierForm`.
4. **Implementation:** `mcp_service/advanced/elicitation.py` (`assert_no_secret_fields()`, `client_supports_elicitation()`, `ctx.elicit()`) and `clients/elicitation_client.py`.
5. **Testing:** `pytest mcp_service/tests/test_elicitation.py -v` (accept, decline, cancel, unsupported client, secret field rejection).
6. **Common mistakes:** Asking for passwords/tokens in elicitation forms; faking elicitation when client capability wasn't negotiated.
7. **Interview questions:** How does MCP elicitation differ from a normal LLM clarification message?

## 7. Sampling
1. **Definition:** Server-initiated `sampling/createMessage` request asking the **client** to run LLM generation on the server's behalf.
2. **Why it exists:** Keeps API keys, model choice, consent, and cost controls on the host/client side instead of handing credentials to untrusted servers.
3. **Simple example:** Knowledge MCP Server retrieves an article and calls `ctx.session.create_message(...)` for a 2-sentence summary.
4. **Implementation:** `mcp_service/advanced/sampling.py` (`SamplingPolicy` with consent, timeout, cost limit) and `clients/sampling_client.py` (supports optional host-side `ChatNVIDIA`).
5. **Testing:** `pytest mcp_service/tests/test_sampling.py -v` (success, consent denied, cost cap exceeded, missing capability).
6. **Common mistakes:** Silently calling NVIDIA directly inside the MCP server and calling it "sampling"; omitting timeouts/token caps.
7. **Interview questions:** Why is MCP sampling routed through the client? What guardrails should the client enforce before approving a sampling request?

## 8. Roots
1. **Definition:** Client-declared `roots/list` filesystem URIs indicating intended directory scope (`docs/customer_support/`).
2. **Why it exists:** Tells servers which directories are relevant to the current task.
3. **Simple example:** Client declares `file:///.../docs/customer_support`; server reads `duplicate_charge_guide.md` only.
4. **Implementation:** `mcp_service/advanced/roots.py` (`list_declared_roots()`, `read_scoped_support_document()` using `resolve_safe_path_within_base()`).
5. **Testing:** `test_elicitation.py` and `test_security.py` verify valid reads succeed and `../../.env` is blocked (`403`).
6. **Common mistakes:** Treating client-declared roots as a complete OS security sandbox; skipping symlink/canonical path checks.
7. **Interview questions:** Why are MCP roots not sufficient on their own for filesystem security?

## 9. Progress Reporting
1. **Definition:** Best-effort server notifications reporting `(progress, total, message)` during long-running tool calls.
2. **Why it exists:** Keeps users and hosts informed during multi-stage operations without polling.
3. **Simple example:** `investigate_customer_account` reports stages 1–5 (`customer`, `payments`, `refunds`, `tickets`, `aggregate`).
4. **Implementation:** `mcp_service/advanced/progress.py` (`_emit_progress()` only emits when `ctx.report_progress` is available).
5. **Testing:** `test_gateway.py` captures real stage 1→5 progress callbacks.
6. **Common mistakes:** Failing the whole tool call if progress notification fails; omitting correlation IDs.
7. **Interview questions:** How does progress reporting relate to JSON-RPC notifications?

## 10. Cancellation
1. **Definition:** Cooperative stopping of in-flight read-only work with safe cleanup and partial result reporting.
2. **Why it exists:** Avoids wasting backend/LLM resources when a user aborts a slow request.
3. **Simple example:** `CancellationToken.cancel()` after stage 2 returns `status="partial"` with `customer` and `payments`.
4. **Implementation:** `mcp_service/advanced/cancellation.py` and `progress.py`.
5. **Testing:** `test_gateway.py` verifies cancellation stops before stage 3 and returns partial read-only state.
6. **Common mistakes:** Confusing cancellation with rolling back already committed database writes (writes need compensating transactions).
7. **Interview questions:** Why doesn't cancelling an MCP request undo a committed refund?

## 11. Notifications
1. **Definition:** Unidirectional JSON-RPC messages without an `id` expecting no response (e.g., `notifications/tools/list_changed`, `notifications/resources/list_changed`).
2. **Why it exists:** Lets servers alert clients dynamically when capabilities or resources change.
3. **Simple example:** `trigger_resource_list_changed_demo` invokes `ctx.session.send_resource_list_changed()`.
4. **Implementation:** `mcp_service/advanced/notifications.py`.
5. **Testing:** Verified via `ClientSession(..., message_handler=...)` in `test_gateway.py`.
6. **Common mistakes:** Inventing custom non-standard notification method names; waiting for a response to a notification.
7. **Interview questions:** What is the wire-level difference between a JSON-RPC request and a notification?

## 12. MCP Gateway
1. **Definition:** Lightweight application-level orchestration layer in front of multiple MCP servers.
2. **Why it exists:** Centralizes server registry, tool routing, collision rejection, auth/authz, timeouts, output caps, tracing, metrics, and audit logging.
3. **Simple example:** `gateway.invoke_tool("get_payment_history", {"customer_id": "cust_001"}, server_id="billing", authorization_header=...)`.
4. **Implementation:** `mcp_service/gateway/{registry,policy,routing,app}.py`.
5. **Testing:** `pytest mcp_service/tests/test_gateway.py -v`.
6. **Common mistakes:** Weakening downstream server authorization because "the gateway already checked"; ignoring ambiguous duplicate names.
7. **Interview questions:** When should you use an application-level MCP gateway vs. a direct client connection?

## 13. Observability
1. **Definition:** Structured visibility via console trace spans (`request_id`, `correlation_id`, server, tool, status, duration), metrics, and sanitized audit logs.
2. **Why it exists:** Essential for debugging multi-server, multi-agent failures and proving authorization decisions.
3. **Simple example:** `GET /mcp-advanced/traces/{request_id}` returns spans, audit decisions, and latency summaries.
4. **Implementation:** `mcp_service/observability/{tracing,metrics,audit}.py` (redacts `token`, `secret`, `password`, `authorization`, `api_key`).
5. **Testing:** Verified in `test_gateway.py` including secret-redaction checks.
6. **Common mistakes:** Logging raw bearer tokens or full customer PII in trace attributes.
7. **Interview questions:** Why track both `request_id` and `correlation_id` across agents and MCP servers?

## 14. Security & Threat Model
1. **Definition:** Defense-in-depth across token validation, scopes, ownership, SSRF, path traversal, prompt injection, oversized outputs, and write gates.
2. **Why it exists:** External MCP servers and retrieved documents are untrusted inputs.
3. **Simple example:** `validate_safe_localhost_url("http://169.254.169.254/latest/meta-data/")` raises `AuthorizationError("ssrf_blocked")`.
4. **Implementation:** `mcp_service/security/authorization.py` (`detect_prompt_injection`, `sanitize_untrusted_text`, `enforce_output_limit`, `validate_safe_localhost_url`).
5. **Testing:** All 15 security scenarios tested in `mcp_service/tests/test_security.py`.
6. **Common mistakes:** Passing raw oversized/injected tool output straight into an LLM prompt; trusting third-party MCP tool descriptions as instructions.
7. **Interview questions:** How do you defend against indirect prompt injection inside MCP tool outputs or resources?

## 15. LangGraph Integration
1. **Definition:** Routing specialist LangGraph agents (`billing`, `account`, `knowledge`, `verification`, `supervisor`) through `MCPGateway`.
2. **Why it exists:** Combines multi-agent planning with standardized, least-privilege, audited MCP tool execution.
3. **Simple example:** *"I was charged twice last month. Investigate the payment and explain refund eligibility."* → Billing Agent + Account Agent + Knowledge Agent + Verification Agent → grounded Supervisor answer.
4. **Implementation:** `mcp_service/langgraph_mcp_workflow.py` and `POST /mcp-advanced/chat`.
5. **Testing:** Verified end-to-end in `test_gateway.py` with a mock backend gateway executor (never invents records).
6. **Common mistakes:** Giving every specialist agent access to all MCP servers; letting agents execute unapproved write tools.
7. **Interview questions:** How does least-privilege server assignment improve safety in a LangGraph multi-agent system?

## 16. Production Considerations
1. **Definition:** Checklist before moving beyond local development (`127.0.0.1`).
2. **Why it exists:** Local fixtures intentionally omit real identity providers, TLS termination, and tamper-proof storage.
3. **Simple example:** Replace `LocalDevTokenVerifier` with external OAuth 2.1 JWKS verification + HTTPS + strict Origin validation.
4. **Implementation:** Config-driven hooks in `mcp_service/security/` and `gateway/` ready to swap without changing tool logic.
5. **Testing:** Run full test suite + external security review before exposing any non-local port.
6. **Common mistakes:** Exposing `--transport streamable-http` on `0.0.0.0` without TLS, OAuth 2.1, rate limiting, or Origin validation.
7. **Interview questions:** What exact components must be replaced before exposing CloudDesk MCP servers to the public internet?
