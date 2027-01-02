# Model Context Protocol (MCP) Fundamentals — CloudDesk Learning Guide

This guide explains how **Model Context Protocol (MCP)** works inside the CloudDesk learning project (`mcp_service/`), how it connects to our existing FastAPI business backend (`backend/`), and how LangChain/LangGraph/NVIDIA NIM consume MCP tools safely.

---

## 1. What is MCP & Why Does It Exist?

Before MCP, every AI application wrote custom, one-off glue code for every data source or API (N apps × M tools = N×M integrations).

**MCP** standardizes the boundary between an AI application and external tools/data:

- **MCP Host**: The user-facing AI app or orchestrator (for example, CloudDesk `ai_service/`, Claude Desktop, VS Code, or Cursor).
- **MCP Client**: The protocol component inside the host that maintains a 1:1 session with a server (our `stdio_client.py`, `http_client.py`, or `langchain-mcp-adapters`' `MultiServerMCPClient`).
- **MCP Server**: A lightweight process/service exposing structured **Tools**, **Resources**, and **Prompts** over a standard transport (`mcp_service/server.py`).

### Why FastAPI endpoints ≠ MCP server
- Our **Business Backend** (`http://127.0.0.1:8000`) provides REST endpoints for customers, payments, refunds, and tickets.
- Our **AI Service Demo Endpoints** (`http://127.0.0.1:8001/mcp-demo/*`) are convenience REST wrappers that act as **MCP Clients** for learning and Swagger testing.
- Our **MCP Server** (`mcp_service/server.py`) speaks **MCP (JSON-RPC 2.0)** over **STDIO** or **Streamable HTTP** (`http://127.0.0.1:8002/mcp`). It never reads the JSON database files directly — it calls the backend REST APIs via HTTPX.

---

## 2. Tools vs. Resources vs. Prompts

| Primitive | Who invokes it? | Purpose in CloudDesk | Examples |
|---|---|---|---|
| **Tools** | Model (with app approval/allowlist) | Execute functions / fetch structured live records | `say_hello`, `get_customer_details`, `get_customer_tickets`, `get_ticket_details`, `get_payment_history`, `get_payment_details`, `get_customer_refunds`, `get_refund_details` |
| **Resources** | Host / Client / Assistant context | Read-only reference data addressed by URI | `policy://refunds`, `policy://subscriptions` |
| **Prompts** | User / Host | Reusable workflow templates (cannot override app security) | `investigate_payment`, `explain_refund_policy`, `troubleshoot_subscription` |

> **Scope note:** All CloudDesk MCP tools in this session are **read-only**. Refund creation/approval remains isolated inside the Session 25 Human-in-the-Loop (HITL) workflow.

---

## 3. JSON-RPC 2.0 & MCP Lifecycle

MCP messages are **JSON-RPC 2.0** objects (we use the official Python `mcp` SDK rather than hand-crafting wire frames).

```text
Client                                          Server (FastMCP)
  | --- initialize (clientInfo, caps) ----------> |
  | <-- initialize result (serverInfo, caps) ---- |  (capability negotiation)
  | --- notifications/initialized --------------> |
  | --- tools/list -----------------------------> |
  | <-- tool definitions + JSON Schema ---------- |  (discovery)
  | --- tools/call (name, arguments) -----------> |
  | <-- CallToolResult (content / isError) ------ |  (invocation)
  | --- close / terminate ----------------------> |  (session shutdown)
```

Typical JSON-RPC request shape (sent automatically by `ClientSession.call_tool`):

```json
{
  "jsonrpc": "2.0",
  "id": 2,
  "method": "tools/call",
  "params": {
    "name": "say_hello",
    "arguments": { "name": "CloudDesk" }
  }
}
```

And response shape:

```json
{
  "jsonrpc": "2.0",
  "id": 2,
  "result": {
    "content": [{ "type": "text", "text": "Hello CloudDesk, I am CloudDesk MCP!" }],
    "isError": false
  }
}
```

---

## 4. Transports: STDIO vs. Streamable HTTP

| Feature | STDIO (default) | Streamable HTTP |
|---|---|---|
| How it runs | Client spawns `python -m mcp_service.server` as a subprocess | Server runs independently at `http://127.0.0.1:8002/mcp` |
| Wire format | Newline-delimited JSON-RPC on `stdin`/`stdout` | HTTP POST/GET (with optional SSE streaming) on a single `/mcp` endpoint |
| Logging rule | **MUST log to `stderr` only** (`stdout` is strictly for JSON-RPC!) | Standard logs go to `stderr`/console |
| Best for | Local desktop hosts, tests, single-machine agents | Shared local services, remote deployment (with auth + TLS + Origin validation) |

> **Deprecated transport:** Legacy HTTP+SSE is intentionally **not** used as the default transport. Use **Streamable HTTP** (`--transport streamable-http`).

---

## 5. FastMCP in `mcp_service/server.py`

`FastMCP` (from the official `mcp` SDK v1.30.0) turns typed Python functions and docstrings into full MCP schemas automatically:

```python
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("CloudDesk MCP", host="127.0.0.1", port=8002)

@mcp.tool()
def say_hello(name: str) -> str:
    """Return a greeting from CloudDesk MCP."""
    return f"Hello {name}, I am CloudDesk MCP!"
```

- `@mcp.tool()` registers a callable tool and derives its JSON Schema from type hints.
- `@mcp.resource("policy://refunds")` registers a read-only URI resource.
- `@mcp.prompt()` registers a reusable prompt template.

---

## 6. Running & Inspecting Locally

### Start the business backend (port 8000)

```powershell
cd "d:\Gen AI\backend"
& "d:\Gen AI\ai_service\.venv\Scripts\python.exe" -m uvicorn main:app --port 8000 --reload
```

### Run MCP server over STDIO (invoked by client)

```powershell
& "d:\Gen AI\ai_service\.venv\Scripts\python.exe" -m mcp_service.clients.stdio_client
```

### Run MCP server over Streamable HTTP (localhost port 8002)

```powershell
& "d:\Gen AI\ai_service\.venv\Scripts\python.exe" -m mcp_service.server --transport streamable-http --host 127.0.0.1 --port 8002
```

Then in another terminal:

```powershell
& "d:\Gen AI\ai_service\.venv\Scripts\python.exe" -m mcp_service.clients.http_client
```

### Using MCP Inspector (Optional External CLI)

> **Note:** MCP Inspector (`npx @modelcontextprotocol/inspector`) requires Node.js/npm and network download if not cached. It was **not executed** in this offline test session; the commands below show standard usage.

```powershell
# Inspect STDIO server
npx @modelcontextprotocol/inspector "d:\Gen AI\ai_service\.venv\Scripts\python.exe" -m mcp_service.server --transport stdio

# Or inspect running Streamable HTTP server
npx @modelcontextprotocol/inspector --transport http --server-url http://127.0.0.1:8002/mcp
```

Expected Inspector UI sections after clicking **Connect**:
- **Tools**: 8 read-only tools (`say_hello`, `get_customer_details`, `get_customer_tickets`, `get_ticket_details`, `get_payment_history`, `get_payment_details`, `get_customer_refunds`, `get_refund_details`)
- **Resources**: `policy://refunds`, `policy://subscriptions`
- **Prompts**: `investigate_payment`, `explain_refund_policy`, `troubleshoot_subscription`

---

## 7. LangChain, LangGraph & NVIDIA NIM Integration

`mcp_service/clients/langgraph_client.py` uses **`langchain-mcp-adapters` v0.3.2**:

1. `MultiServerMCPClient` connects to `clouddesk` over `stdio` or `streamable_http`.
2. `await client.get_tools()` returns standard LangChain `BaseTool` objects.
3. `filter_tools_for_agent(tools, agent_id)` enforces **application-layer** allowlists (`AGENT_MCP_ALLOWLISTS`):
   - `billing_agent`: `get_customer_details`, `get_payment_history`, `get_payment_details`
   - `refund_agent`: billing tools + `get_customer_refunds`, `get_refund_details`
   - `account_agent`: `get_customer_details`, `get_customer_tickets`, `get_ticket_details`
   - `knowledge_agent`: `say_hello`
4. A bounded LangGraph `StateGraph(MessagesState)` wires `assistant` → `tools_condition` → `ToolNode(tools)` → `assistant` with `recursion_limit=8`.
5. `ChatNVIDIA` (from `ai_service/langchain_service/model.py`) is used lazily for live calls. Calling `/mcp-demo/chat` requires valid `NVIDIA_API_KEY` credentials and a tool-calling-capable model; offline tests inject a deterministic fake model instead of fabricating NVIDIA outputs.

---

## 8. Security Boundaries

- **Localhost binding only:** `--transport streamable-http` refuses non-`127.0.0.1` / non-`localhost` hosts in development.
- **No direct database access:** MCP tools call `backend/` REST APIs through HTTPX (`backend_get()`), with timeouts and sanitized errors.
- **Input validation:** `validate_identifier()` rejects unsafe IDs before constructing backend URLs.
- **Customer-level authorization:** Single-record lookups (`get_payment_details`, `get_refund_details`, `get_ticket_details`) verify `record["customer_id"] == customer_id` and return HTTP `403` error payloads on mismatch.
- **Bearer token propagation:** If `MCP_BACKEND_AUTH_TOKEN` is set, it is forwarded as `Authorization: Bearer ...` and never logged.
- **Read-only surface:** No write/refund-creation/approval tools are exposed via MCP.
- **STDIO hygiene:** Logging uses `sys.stderr` exclusively so `stdout` never carries non-JSON-RPC noise.
- **Prompt safety:** MCP prompt templates cannot override application security rules or allowlists.

---

## 9. Debugging Checklist

| Symptom | Likely Cause | Fix |
|---|---|---|
| STDIO client hangs or fails JSON parse | Something printed to `stdout` in server | Switch logs/prints to `sys.stderr` |
| `503 Business backend is unavailable` | Backend FastAPI not running on port 8000 | Start `uvicorn main:app --port 8000` inside `backend/` |
| `403 ... does not belong to the specified customer` | Customer ID mismatch on single-record lookup | Pass the owning `customer_id` |
| Streamable HTTP connection refused | MCP HTTP server not started on port 8002 | Run `python -m mcp_service.server --transport streamable-http --port 8002` |
| `jiter` DLL error on Windows | Native OpenAI SDK response parser blocked | Keep using `ai_service`'s `cast_to=ChatCompletion` / `ChatNVIDIA` path |
| `/mcp-demo/chat` returns `502` | Missing `NVIDIA_API_KEY` or model lacks tool-calling support | Configure `.env` with a tool-calling NVIDIA NIM model |
