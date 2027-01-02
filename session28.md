# Session 28 — Model Context Protocol (MCP) Integration

*(Git commit: Session 29)*

## Objective

Extend the CloudDesk AI Customer Support project with **Model Context Protocol (MCP)** using the official Python MCP SDK (`FastMCP`), STDIO and Streamable HTTP transports, read-only business API tools over HTTPX, resources, prompts, `langchain-mcp-adapters`, LangGraph `ToolNode` integration, FastAPI demo endpoints, documentation, and `pytest` tests — without introducing Docker, Redis, PostgreSQL, Kafka, or `uv`.

---

## Packages Installed & Verified

Added to [ai_service/requirements.txt](ai_service/requirements.txt) (installed via `python -m pip` inside `ai_service/.venv`):

- `mcp>=1.30.0,<2.0.0` (installed: `1.30.0`)
- `langchain-mcp-adapters>=0.3.2,<0.4.0` (installed: `0.3.2`)
- `pytest>=9.0.0` (installed: `9.2.0`)

---

## What Changed, Why & Use for Learning

### 1. FastMCP Server & Config (`mcp_service/`)
- **`mcp_service/config.py`**: Loads `BUSINESS_API_URL` (`http://127.0.0.1:8000`), `MCP_HTTP_HOST` (`127.0.0.1`), `MCP_HTTP_PORT` (`8002`), `HTTP_TIMEOUT_SECONDS` (`10.0`), and optional `MCP_BACKEND_AUTH_TOKEN`. Configures logging strictly to `sys.stderr` so STDIO JSON-RPC frames on `stdout` are never corrupted. Provides `validate_identifier()` and `backend_get()` (HTTPX with timeouts, bearer token forwarding, and sanitized HTTP/network/JSON errors).
- **`mcp_service/server.py`**: Initializes `FastMCP("CloudDesk MCP")`, registers 8 read-only tools, 2 resources, and 3 prompts, defines application-layer `AGENT_MCP_ALLOWLISTS`, and supports `--transport stdio` (default) and `--transport streamable-http` (enforcing `127.0.0.1` / `localhost` binding only; legacy HTTP+SSE is intentionally not the default).

### 2. Read-Only MCP Tools (`mcp_service/tools/`)
Why: MCP tools should reuse the existing FastAPI backend over HTTPX rather than reading JSON database files directly. Single-record lookups verify customer ownership so one customer's ID cannot retrieve another customer's payment, refund, or ticket.
- `hello.py` → `say_hello(name)`
- `customer.py` → `get_customer_details(customer_id)`, `get_customer_tickets(customer_id)`
- `payments.py` → `get_payment_history(customer_id)`, `get_payment_details(customer_id, payment_id)` (403 on owner mismatch)
- `refunds.py` → `get_customer_refunds(customer_id)`, `get_refund_details(customer_id, refund_id)` (403 on owner mismatch)
- `tickets.py` → `get_ticket_details(customer_id, ticket_id)` (403 on owner mismatch, preserves backend schema)

No write, refund-creation, or approval tools are exposed via MCP in this session.

### 3. Resources & Prompts (`mcp_service/resources/`, `mcp_service/prompts/`)
Why: Demonstrates the distinction between callable **Tools**, read-only URI **Resources**, and reusable **Prompt** templates.
- Resources: `policy://refunds` (`billing_policy.md`), `policy://subscriptions` (`subscription_policy.md`) with synthetic fallbacks.
- Prompts: `investigate_payment(customer_id)`, `explain_refund_policy()`, `troubleshoot_subscription(customer_id)` (validates `customer_id`; cannot override application security boundaries).

### 4. MCP Clients (`mcp_service/clients/`)
- **`stdio_client.py`**: Launches `python -m mcp_service.server --transport stdio` via official `mcp.client.stdio.stdio_client` and `ClientSession`, passing an allowlisted environment subset (no LLM API keys). Demonstrates initialize, capability negotiation, discovery, tool invocation, resource read, prompt fetch, and clean shutdown.
- **`http_client.py`**: Connects to `http://127.0.0.1:8002/mcp` via official `mcp.client.streamable_http.streamable_http_client`.
- **`langgraph_client.py`**: Connects via `langchain_mcp_adapters.client.MultiServerMCPClient`, enforces application-layer `AGENT_MCP_ALLOWLISTS`, and compiles a bounded `StateGraph(MessagesState)` with `ToolNode` and `tools_condition` (`recursion_limit=8`). Lazily uses `ChatNVIDIA` for live calls and explicitly reports errors if credentials or tool-calling support are unavailable.

### 5. FastAPI Demo Endpoints (`ai_service/main.py`, `ai_service/schemas.py`, `ai_service/README.md`)
Convenience REST wrappers acting as **MCP Clients** (distinct from the MCP transport endpoint `/mcp`), bringing total OpenAPI operations from **159 → 166**:
- `POST /mcp-demo/hello`
- `GET /mcp-demo/tools` (supports `?transport=stdio|streamable-http&agent_id=...`)
- `GET /mcp-demo/resources`
- `GET /mcp-demo/prompts`
- `POST /mcp-demo/invoke` (enforces `AGENT_MCP_ALLOWLISTS`, returns `403` when disallowed)
- `POST /mcp-demo/chat` (LangGraph + `langchain-mcp-adapters` + `ChatNVIDIA`)
- `GET /mcp-demo/health` (STDIO probe + localhost Streamable HTTP reachability)

### 6. Documentation
- Created [docs/mcp_fundamentals.md](docs/mcp_fundamentals.md) covering Host/Client/Server architecture, Tools vs Resources vs Prompts, JSON-RPC 2.0 lifecycle, STDIO vs Streamable HTTP, FastMCP, MCP Inspector commands (marked as not executed offline), LangChain/LangGraph/NVIDIA NIM integration, security boundaries, and debugging checklist.

---

## Tests Executed & Results

Executed:

```powershell
& "d:\Gen AI\ai_service\.venv\Scripts\python.exe" -m pytest "d:\Gen AI\mcp_service\tests" -v
```

Result: **20 passed, 0 failed** (14 pre-existing `Duplicate Operation ID` FastAPI OpenAPI warnings for earlier `/search/*` and `/query/*` routes) in `120.61s`.

Verified coverage:
- `test_tools.py` (13 tests): `say_hello`, unsafe ID rejection, customer/payment/refund/ticket tools with mocked HTTPX transport, cross-customer `403` ownership guards, backend `404`/`500`/`502`/`503`/`504` sanitization, bearer token propagation, read-only tool registry check, `AGENT_MCP_ALLOWLISTS` filtering.
- `test_resources.py` (3 tests): policy resource contents, prompt templates & validation, FastMCP registration counts (8 tools, 2 resources, 3 prompts).
- `test_integration.py` (4 tests):
  - Real STDIO subprocess lifecycle + ephemeral mock HTTP backend (`get_payment_details` valid + `403` mismatch) + resource read + prompt fetch.
  - Real localhost Streamable HTTP server startup, discovery, and `say_hello` invocation.
  - `MultiServerMCPClient` tool loading + `billing_agent` allowlist + LangGraph `StateGraph`/`ToolNode` execution with deterministic fake chat model.
  - FastAPI `/mcp-demo/*` `TestClient` checks, OpenAPI op count (`166`), `403` agent allowlist enforcement, and `jiter` not loaded (`False`).

---

## Limitations & Notes

- **Live NVIDIA NIM calls** (`/mcp-demo/chat` with real `ChatNVIDIA`) were **not executed** in this offline test run; LangGraph integration was verified with a deterministic fake tool-calling model.
- **MCP Inspector CLI** (`npx @modelcontextprotocol/inspector`) was **not executed** in this offline environment; commands and expected UI sections are documented in `docs/mcp_fundamentals.md`.
- **No direct live backend run** against `backend/` port `8000` was executed during pytest; STDIO integration tests ran against an ephemeral `127.0.0.1` mock HTTP backend matching the exact FastAPI routes and schemas.
- **Security scope**: Local development only (`127.0.0.1`, no production auth/TLS/Origin enforcement on the MCP HTTP server itself).
