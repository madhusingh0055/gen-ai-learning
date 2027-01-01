# Session 10 — LangChain Tools, `bind_tools()`, `create_agent()` & Middleware

**Date:** 2027-01-01  
**Project Folders:** `d:\Gen AI\ai_service` (port `8001`) → `d:\Gen AI\backend` (port `8000`)

## Goal
Reimplement the native Python investigation agent using modern **LangChain 1.7.1** APIs (`@tool`, `StructuredTool`, `BaseTool`, `bind_tools()`, `create_agent()`, and built-in/custom middleware) while preserving all 16 previous endpoints untouched.

## Changes Made (What, Why & Use)

### 1. [langchain_service/tools.py](file:///d:/Gen%20AI/ai_service/langchain_service/tools.py) *(new)*
- Wrapped all 6 existing read-only backend functions with `@tool` and explicit Pydantic `args_schema` (`CustomerIdInput`, `PaymentIdInput`, `RefundIdInput` with `extra="forbid"`):
  - `get_customer_details`, `get_payment_history`, `get_payment_details`, `get_customer_refunds`, `get_refund_details`, `get_customer_tickets`
- Demonstrated all 3 LangChain tool creation approaches:
  - `@tool` decorator (main implementation)
  - `StructuredTool.from_function()` (`customer_details_structured_tool`)
  - `BaseTool` subclass (`GetCustomerDetailsBaseTool`)
- Auto-generates OpenAI-compatible JSON schemas from Python type hints + Pydantic models.

### 2. [langchain_service/middleware.py](file:///d:/Gen%20AI/ai_service/langchain_service/middleware.py) *(new)*
- Uses verified **`langchain 1.7.1`** built-in middleware APIs:
  - `ModelCallLimitMiddleware(run_limit=5, exit_behavior="end")`
  - `ToolCallLimitMiddleware(run_limit=10, exit_behavior="continue")`
  - `ModelRetryMiddleware(max_retries=2, retry_on=TRANSIENT_ERRORS, on_failure="error")`
  - `ToolRetryMiddleware(max_retries=2, retry_on=TRANSIENT_ERRORS, on_failure="continue")`
  - `ToolErrorMiddleware(on_error=handle_tool_error)` *(caught during testing: `on_error` is required in `langchain 1.7.1`)*
- Implements two custom per-run middlewares with `@wrap_model_call` and `@wrap_tool_call`:
  - Logs model call count and latency (never logging API keys or private reasoning).
  - Logs tool name/args/latency and skips repeated identical tool calls with a clean `ToolMessage`.
- Uses a fresh per-run `tracker` dict (no shared mutable state across concurrent requests).

### 3. [langchain_service/agent.py](file:///d:/Gen%20AI/ai_service/langchain_service/agent.py) *(new)*
- **`run_bind_tools_chat()` (`POST /langchain/tools`):** Uses `llm.bind_tools(LANGCHAIN_TOOLS)` and clearly demonstrates that `bind_tools()` only exposes tool schemas—Python executes each tool manually and sends `ToolMessage` results back with matching `tool_call_id`s.
- **`run_langchain_agent()` (`POST /langchain/agent`):** Uses modern `from langchain.agents import create_agent` with `middleware=middleware`, measuring actual `execution_time_ms`, `model_calls`, `tools_used`, `total_tokens` (when present), and explicit `status`.
- *Note:* `create_agent()` is built on **LangGraph** internally; no custom LangGraph workflows are written in this session.

### 4. [langchain_service/examples.py](file:///d:/Gen%20AI/ai_service/langchain_service/examples.py), [schemas.py](file:///d:/Gen%20AI/ai_service/schemas.py), [main.py](file:///d:/Gen%20AI/ai_service/main.py), [README.md](file:///d:/Gen%20AI/ai_service/README.md)
- Added `demo_langchain_tools_offline()` and `demo_agent_comparison()`.
- Added `POST /langchain/tools` and `POST /langchain/agent` (**18 total endpoints** preserved).

## Native Agent vs. LangChain `create_agent()` Comparison

| Dimension | Native Python Agent (`agent.py`, 331 lines) | LangChain Agent (`langchain_service/agent.py`, 207 lines + `middleware.py`, 130 lines) |
|---|---|---|
| Tool schemas | Handwritten OpenAI dicts in `tool_registry.py` | Auto-generated from `@tool` + Pydantic `args_schema` |
| Execution loop | Explicit Python `for` loop | Managed internally by `create_agent()` (LangGraph) |
| Tool execution | Manual `execute_tool()` dispatch | Automatic inside `create_agent()` (manual in `bind_tools()`) |
| Message management | Manual dict list (`role: "tool"`) | Typed `SystemMessage`, `HumanMessage`, `AIMessage`, `ToolMessage` |
| Error / retry / limits | Handwritten guards inside loop | Composable built-in & custom middleware |
| Extensibility | Full low-level control, zero framework deps | Swap models/tools/middleware cleanly |

## Verification (Real Backend + Scripted `BaseChatModel`)
Ran `test_lc_agent.py` against the live local `d:\Gen AI\backend` server:
- Verified `@tool`, `StructuredTool.from_function()`, and `BaseTool` subclass against real backend data (`cust_001` → `pro`, `active`).
- Verified `bind_tools()` manual execution returning `tools_used` with matching `ToolMessage`.
- Verified `create_agent()` multi-step investigation (`get_payment_history` → `get_customer_refunds` → `get_refund_details`), `model_calls=4`, and `total_tokens=535`.
- Verified custom middleware skipped duplicate `get_customer_details("cust_001")`.
- Verified invalid customer `C999`, unavailable backend, greeting (0 tools, 1 model call), `max_model_calls=2` limit, blank-input `400`, all 18 endpoints in `app.openapi()`, and `jiter loaded: False`.
- **Limitation:** Live NVIDIA NIM tool-calling and browser Swagger testing were not performed from the sandbox because outbound network access is disabled (and `.env` secrets were not read).

## Run Locally
```powershell
# Terminal 1 — Business Backend (port 8000)
cd "d:\Gen AI\backend"
.\.venv\Scripts\Activate.ps1
python -m uvicorn main:app --port 8000 --reload

# Terminal 2 — AI Service (port 8001)
cd "d:\Gen AI\ai_service"
.\.venv\Scripts\Activate.ps1
python -m langchain_service.examples          # offline demos + comparison
python -m langchain_service.examples --live   # live NVIDIA NIM comparison
python -m uvicorn main:app --port 8001 --reload
```
Swagger UI: `http://127.0.0.1:8001/docs` → **`POST /langchain/tools`** and **`POST /langchain/agent`**
